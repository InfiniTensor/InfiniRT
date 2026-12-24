#include <dlfcn.h>
#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <thread>
#include <vector>

#include "device_probe.h"

namespace {
// Checking the copy alone can miss a lost marker when replay happens to
// finish in time. Count actual device records independently of captured nodes.
thread_local cudaStream_t watched_stream = nullptr;
thread_local unsigned markers = 0;
}  // namespace

extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  static auto record = reinterpret_cast<decltype(&cudaEventRecord)>(
      dlsym(RTLD_NEXT, "cudaEventRecord"));
  if (!record) return cudaErrorNotSupported;
  const auto status = record(event, stream);
  if (status == cudaSuccess && stream && watched_stream == stream) {
    cudaStreamCaptureStatus capture{};
    if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
        capture == cudaStreamCaptureStatusNone)
      ++markers;
  }
  return status;
}

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
#define CHECK(x)                                        \
  do {                                                  \
    if (!(x)) {                                         \
      std::cerr << __LINE__ << ": " << #x << std::endl; \
      return 1;                                         \
    }                                                   \
  } while (0)
#define OK(x) CHECK((x) == r::kSuccess)

constexpr int num_threads = 4, repeats = 1024;
std::atomic<int> done{0}, allocated{0}, ready{0};
std::atomic<bool> failed{false};
bool rendezvous(std::atomic<int>& arrived) {
  ++arrived;
  while (arrived.load() < num_threads) {
    if (failed.load()) return false;
    std::this_thread::yield();
  }
  return true;
}
#define THREAD_OK(x)                                                           \
  do {                                                                         \
    auto code = (x);                                                           \
    if (code != r::kSuccess) {                                                 \
      std::fprintf(stderr, "thread %d at %d %s status %d\n", id, __LINE__, #x, \
                   int(code));                                                 \
      failed.store(true);                                                      \
      return;                                                                  \
    }                                                                          \
  } while (false)
void run(int id, int cards) {
  set_runtime_device_type(Device::Type::kHygon);
  const int index = id % cards;
  THREAD_OK(r::SetDevice(index));
  r::Stream a{}, b{};
  r::Event event{};
  THREAD_OK(r::StreamCreate(&a));
  const bool nonblocking = id >= num_threads / 2;
  if (nonblocking) {
    THREAD_OK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
  } else {
    THREAD_OK(r::StreamCreate(&b));
  }
  THREAD_OK(r::EventCreate(&event));
  void *src = nullptr, *dst = nullptr;
  std::array<unsigned char, 65536> out{};
  THREAD_OK(r::Malloc(&src, out.size()));
  THREAD_OK(r::Malloc(&dst, out.size()));
  // DTK rejects the first native reservation on another device during
  // capture (900), even with thread-local capture. Race cold allocations
  // across all devices, then race capture across the same workers.
  if (!rendezvous(allocated)) return;
  THREAD_OK(r::StreamBeginCapture(
      b, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
  THREAD_OK(r::MemcpyAsync(dst, src, out.size(), r::kMemcpyDeviceToDevice, b));
  auto end = r::StreamEndCaptureChecked(b);
  THREAD_OK(end.status);
  r::GraphExec exec{};
  THREAD_OK(r::GraphInstantiate(&exec, end.graph));
  // Synchronous D2H uses the legacy default stream and would invalidate
  // another thread's capture on a blocking stream (DTK status 906).
  if (!rendezvous(ready)) return;
  // Keep a separate D2D snapshot after each launch. Checking only dst
  // after synchronization would miss stale intermediate results.
  constexpr int batch = 32;
  void* storage = nullptr;
  THREAD_OK(r::Malloc(&storage, batch * out.size()));
  auto* snapshots = static_cast<unsigned char*>(storage);
  for (int round = 0; round < 8; ++round) {
    const int base = id * 47 + round * batch;
    for (int i = 0; i < batch; ++i) {
      THREAD_OK(r::MemsetAsync(src, base + i, out.size(), b));
      THREAD_OK(r::GraphLaunch(exec, b));
      THREAD_OK(r::MemcpyAsync(snapshots + i * out.size(), dst, out.size(),
                               r::kMemcpyDeviceToDevice, b));
    }
    if (round % 2) {
      THREAD_OK(r::DeviceSynchronize());
    } else {
      THREAD_OK(r::StreamSynchronize(b));
    }
    for (int i = 0; i < batch; ++i) {
      THREAD_OK(cudaMemcpy(out.data(), snapshots + i * out.size(), out.size(),
                           cudaMemcpyDeviceToHost));
      for (auto c : out)
        if (c != static_cast<unsigned char>(base + i)) {
          std::fprintf(stderr, "thread %d round %d snapshot %d mismatch\n", id,
                       round, i);
          return;
        }
    }
  }
  THREAD_OK(r::Free(storage));
  // Also cover launches with no wait history and a single old wait.
  for (int j = 0; j < 3 * repeats; ++j) {
    unsigned char value = static_cast<unsigned char>(id * 47 + j + 1);
    const bool wait = j == repeats || j >= 2 * repeats;
    THREAD_OK(r::MemsetAsync(src, value, out.size(), wait ? a : b));
    if (wait) {
      THREAD_OK(r::EventRecord(event, a));
      THREAD_OK(r::StreamWaitEvent(b, event, 0));
    }
    THREAD_OK(r::GraphLaunch(exec, b));
    // Exercise each completion path with all three wait histories.
    // Nonblocking streams do not participate in default-stream ordering.
    const int boundary = (j / 32) % (nonblocking ? 6 : 10);
    void* result = dst;
    switch (boundary) {
      case 0:
        THREAD_OK(r::StreamSynchronize(b));
        break;
      case 1:
        THREAD_OK(r::DeviceSynchronize());
        break;
      case 2:
      case 6:
      case 8: {
        auto stream = boundary == 2 ? b : nullptr;
        if (boundary == 8) stream = cudaStreamLegacy;
        auto status = r::StreamQuery(stream);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (r::IsEventNotReady(status)) {
          if (std::chrono::steady_clock::now() >= deadline) {
            std::fprintf(stderr, "thread %d iteration %d query timeout\n", id,
                         j);
            failed.store(true);
            return;
          }
          std::this_thread::yield();
          status = r::StreamQuery(stream);
        }
        THREAD_OK(status);
        break;
      }
      case 3:
        THREAD_OK(r::EventRecord(event, b));
        THREAD_OK(r::EventSynchronize(event));
        break;
      case 4:
        THREAD_OK(r::EventRecord(event, b));
        THREAD_OK(r::StreamWaitEvent(a, event, 0));
        THREAD_OK(r::StreamSynchronize(a));
        break;
      case 5:
        THREAD_OK(
            r::MemcpyAsync(src, dst, out.size(), r::kMemcpyDeviceToDevice, b));
        THREAD_OK(r::StreamSynchronize(b));
        result = src;
        break;
      case 7:
        break;  // Only the synchronous D2H below orders the read.
      case 9:
        THREAD_OK(r::StreamSynchronize(cudaStreamLegacy));
        break;
    }
    // For explicit boundaries bypass the wrapper's D2H marker so it
    // cannot hide a stale result from the operation under test.
    if (boundary == 7) {
      THREAD_OK(
          r::Memcpy(out.data(), result, out.size(), r::kMemcpyDeviceToHost));
    } else {
      THREAD_OK(
          cudaMemcpy(out.data(), result, out.size(), cudaMemcpyDeviceToHost));
    }
    for (auto c : out)
      if (c != value) {
        std::fprintf(stderr, "thread %d iteration %d mismatch\n", id, j);
        return;
      }
    int actual = -1;
    THREAD_OK(r::GetDevice(&actual));
    if (actual != index || runtime_device_type() != Device::Type::kHygon)
      return;
  }
  // Race per-stream cleanup against device synchronization on peer
  // threads, then check that the destroyed stream's work completed.
  THREAD_OK(r::MemsetAsync(src, 73, out.size(), b));
  THREAD_OK(r::GraphLaunch(exec, b));
  THREAD_OK(r::StreamDestroy(b));
  THREAD_OK(r::DeviceSynchronize());
  THREAD_OK(cudaMemcpy(out.data(), dst, out.size(), cudaMemcpyDeviceToHost));
  for (auto c : out)
    if (c != 73) return;
  THREAD_OK(r::GraphExecDestroy(exec));
  THREAD_OK(r::GraphDestroy(end.graph));
  THREAD_OK(r::Free(src));
  THREAD_OK(r::Free(dst));
  THREAD_OK(r::EventDestroy(event));
  THREAD_OK(r::StreamDestroy(a));
  ++done;
}

#undef THREAD_OK
int join_after_replay() {
  std::array<unsigned char, 65536> out{};
  void *src = nullptr, *dst = nullptr;
  OK(r::Malloc(&src, out.size()));
  OK(r::Malloc(&dst, out.size()));
  r::Stream a{}, b{};
  OK(r::StreamCreate(&a));
  OK(r::StreamCreate(&b));
  r::Event ready{}, done{}, external{};
  OK(r::EventCreate(&ready));
  OK(r::EventCreate(&done));
  OK(r::EventCreate(&external));
  constexpr auto mode = r::StreamCaptureMode::kStreamCaptureModeThreadLocal;
  OK(r::StreamBeginCapture(b, mode));
  OK(r::MemcpyAsync(dst, src, out.size(), r::kMemcpyDeviceToDevice, b));
  auto copy = r::StreamEndCaptureChecked(b);
  OK(copy.status);
  r::GraphExec exec{};
  OK(r::GraphInstantiate(&exec, copy.graph));

  for (int trial = 0; trial < 6; ++trial) {
    const bool flags = trial % 2;
    const unsigned char value = 47 + trial;
    OK(r::MemsetAsync(src, value, out.size(), b));
    watched_stream = b;
    markers = 0;
    OK(r::GraphLaunch(exec, b));
    OK(r::StreamBeginCapture(a, mode));
    OK(r::MemsetAsync(src, 17, out.size(), a));
    OK(r::EventRecord(ready, a));
    OK(r::StreamWaitEvent(b, ready, 0));
    OK(r::MemcpyAsync(dst, src, out.size(), r::kMemcpyDeviceToDevice, b));
    if (flags)
      OK(r::EventRecordWithFlags(external, b, cudaEventRecordExternal));
    OK(r::EventRecord(done, b));
    OK(r::StreamWaitEvent(a, done, 0));
    if (trial >= 2) {
      const auto status =
          trial < 4 ? r::StreamQuery(b) : r::StreamSynchronize(b);
      CHECK(status == cudaErrorStreamCaptureUnsupported);
      (void)r::GetLastError();
    }
    CHECK(markers == 0);
    auto joined = r::StreamEndCaptureChecked(a);
    OK(joined.status);
    // Do not launch the newly captured graph. Its event on B cannot
    // complete the earlier copy.
    OK(r::StreamSynchronize(b));
    CHECK(markers == 1);
    OK(r::StreamSynchronize(b));
    CHECK(markers == 1);
    watched_stream = nullptr;
    OK(cudaMemcpy(out.data(), dst, out.size(), cudaMemcpyDeviceToHost));
    for (auto byte : out) CHECK(byte == value);
    OK(r::GraphDestroy(joined.graph));
  }

  OK(r::GraphExecDestroy(exec));
  OK(r::GraphDestroy(copy.graph));
  OK(r::EventDestroy(external));
  OK(r::EventDestroy(ready));
  OK(r::EventDestroy(done));
  OK(r::StreamDestroy(a));
  OK(r::StreamDestroy(b));
  OK(r::Free(src));
  OK(r::Free(dst));
  return 0;
}

int external_stream_lifetime() {
  void* dst = nullptr;
  OK(r::Malloc(&dst, 65536));
  r::Event event{};
  OK(r::EventCreate(&event));
  for (int round = 0; round < 8; ++round) {
    r::Stream stream{};
    OK(cudaStreamCreateWithFlags(
        &stream, round % 2 ? cudaStreamNonBlocking : cudaStreamDefault));
    OK(r::StreamBeginCapture(
        stream, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
    OK(r::MemsetAsync(dst, round + 1, 65536, stream));
    auto end = r::StreamEndCaptureChecked(stream);
    OK(end.status);
    r::GraphExec exec{};
    OK(r::GraphInstantiate(&exec, end.graph));
    OK(r::GraphLaunch(exec, stream));
    if (round & 2) {
      OK(r::EventRecord(event, stream));
      OK(r::EventSynchronize(event));
    } else {
      OK(cudaStreamSynchronize(stream));
    }
    OK(cudaStreamDestroy(stream));
    OK(r::DeviceSynchronize());
    OK(r::DeviceSynchronize());
    std::array<unsigned char, 65536> out{};
    OK(cudaMemcpy(out.data(), dst, out.size(), cudaMemcpyDeviceToHost));
    for (auto byte : out) CHECK(byte == round + 1);
    OK(r::GraphExecDestroy(exec));
    OK(r::GraphDestroy(end.graph));
  }
  OK(r::EventDestroy(event));
  OK(r::Free(dst));
  return 0;
}

int cross_device_completion() {
  std::array<unsigned char, 65536> out{};
  void *src = nullptr, *dst = nullptr;
  OK(r::Malloc(&src, out.size()));
  OK(r::Malloc(&dst, out.size()));
  r::Event event{};
  OK(r::EventCreate(&event));
  for (bool nonblocking : {false, true}) {
    for (int mode = 0; mode < 7; ++mode) {
      r::Stream stream{};
      if (nonblocking) {
        OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      } else {
        OK(r::StreamCreate(&stream));
      }
      OK(r::StreamBeginCapture(
          stream, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
      OK(r::MemcpyAsync(dst, src, out.size(), r::kMemcpyDeviceToDevice,
                        stream));
      auto end = r::StreamEndCaptureChecked(stream);
      OK(end.status);
      r::GraphExec exec{};
      OK(r::GraphInstantiate(&exec, end.graph));
      const auto value =
          static_cast<unsigned char>(mode + (nonblocking ? 9 : 1));
      OK(r::MemsetAsync(src, value, out.size(), stream));
      OK(r::GraphLaunch(exec, stream));
      if (mode == 4) OK(r::DeviceSynchronize());
      if (mode == 5) OK(r::StreamSynchronize(stream));
      if (mode == 6) {
        OK(r::EventRecord(event, stream));
        OK(r::EventSynchronize(event));
      }
      const int caller = mode == 3 ? 0 : 1;
      OK(r::SetDevice(caller));
      const bool destroy = mode == 0 || mode == 3;
      if (destroy) {
        OK(r::StreamDestroy(stream));
      } else if (mode == 2) {
        auto status = r::StreamQuery(stream);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (r::IsEventNotReady(status)) {
          CHECK(std::chrono::steady_clock::now() < deadline);
          std::this_thread::yield();
          status = r::StreamQuery(stream);
        }
        OK(status);
      } else {
        OK(r::StreamSynchronize(stream));
      }
      int actual = -1;
      OK(r::GetDevice(&actual));
      CHECK(actual == caller);
      OK(r::SetDevice(0));
      if (destroy) OK(r::DeviceSynchronize());
      OK(cudaMemcpy(out.data(), dst, out.size(), cudaMemcpyDeviceToHost));
      for (auto byte : out) CHECK(byte == value);
      if (!destroy) OK(r::StreamDestroy(stream));
      OK(r::GraphExecDestroy(exec));
      OK(r::GraphDestroy(end.graph));
    }
  }
  OK(r::EventDestroy(event));
  OK(r::Free(src));
  OK(r::Free(dst));
  return 0;
}

bool stress(int cards) {
  std::vector<std::thread> threads;
  for (int i = 0; i < num_threads; ++i) threads.emplace_back(run, i, cards);
  for (auto& t : threads) t.join();
  std::printf("devices=%d threads=%d rounds=%d passed_threads=%d\n", cards,
              num_threads, 3 * repeats, done.load());
  return done == num_threads;
}
}  // namespace

int main() {
  using Legacy = infini::rt::runtime::Runtime<infini::rt::Device::Type::kHygon>;
  [[maybe_unused]] decltype(Legacy::StreamSynchronize) sync =
      Legacy::StreamSynchronize;
  [[maybe_unused]] decltype(Legacy::GraphLaunch) launch = Legacy::GraphLaunch;
  auto type = Device::Type::kHygon;
  int count;
  if (int status = test::ProbeDevices(type, count)) return status;
  DeviceGuard guard(type, 0, true);
  const auto caps = r::GetExtensionCapabilities();
  CHECK(caps.graph_exec_update);
  r::Stream a{}, b{};
  OK(r::StreamCreate(&a));
  OK(r::StreamCreate(&b));
  const auto context = r::CurrentGraphContext(a);
  if (caps.stream_context) {
    CHECK(context.scope == r::GraphContext::Scope::Native);
  } else if (caps.current_context) {
    CHECK(context.scope == r::GraphContext::Scope::Current);
  } else {
    CHECK(!context.valid());
  }
  CHECK(r::SetDevice(count) != r::kSuccess);
  CHECK(r::PeekAtLastError() != r::kSuccess);
  CHECK(r::GetLastError() != r::kSuccess);
  OK(r::PeekAtLastError());
  r::Event ready{}, done{};
  OK(r::EventCreateWithFlags(&ready, cudaEventDisableTiming));
  OK(r::EventCreateWithFlags(&done, cudaEventBlockingSync));
  OK(cudaLaunchHostFunc(
      a,
      [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(80)); },
      nullptr));
  OK(r::EventRecord(ready, a));
  CHECK(r::IsEventNotReady(r::StreamQuery(a)));
  CHECK(r::IsEventNotReady(r::EventQuery(ready)));
  OK(r::StreamWaitEvent(b, ready, 0));
  OK(r::StreamSynchronize(b));
  OK(r::StreamQuery(a));
  if (count > 1) {
    DeviceGuard other(type, 1, true);
    if (caps.stream_context) CHECK(!r::CurrentGraphContext(a).valid());
    r::Stream peer{};
    OK(r::StreamCreate(&peer));
    OK(r::StreamWaitEvent(peer, ready, 0));
    OK(r::StreamSynchronize(peer));
    OK(r::StreamDestroy(peer));
  }
  void *x = nullptr, *y = nullptr;
  OK(r::Malloc(&x, 512));
  OK(r::Malloc(&y, 512));
  OK(r::StreamBeginCapture(
      a, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
  OK(r::MemsetAsync(x, 37, 512, a));
  OK(r::EventRecord(ready, a));
  OK(r::StreamWaitEvent(b, ready, 0));
  OK(r::MemcpyAsync(y, x, 512, r::kMemcpyDeviceToDevice, b));
  OK(r::EventRecord(done, b));
  OK(r::StreamWaitEvent(a, done, 0));
  auto end = r::StreamEndCaptureChecked(a);
  CHECK(end.status == r::kSuccess && end.graph);
  r::GraphExec exec{};
  OK(r::GraphInstantiate(&exec, end.graph));
  OK(r::GraphLaunch(exec, a));
  OK(r::StreamSynchronize(a));
  unsigned char value = 0;
  OK(r::Memcpy(&value, y, 1, r::kMemcpyDeviceToHost));
  CHECK(value == 37);
  OK(r::GraphExecDestroy(exec));
  OK(r::GraphDestroy(end.graph));
  CHECK(r::GetExtensionCapabilities().event_record_flags);
  OK(r::StreamBeginCapture(a, r::StreamCaptureMode::kStreamCaptureModeGlobal));
  OK(r::EventRecordWithFlags(ready, a, cudaEventRecordExternal));
  OK(r::StreamWaitEvent(a, ready, cudaEventWaitExternal));
  auto events = r::StreamEndCaptureChecked(a);
  CHECK(events.status == r::kSuccess && events.graph);
  size_t nodes = 0;
  OK(cudaGraphGetNodes(static_cast<cudaGraph_t>(events.graph), nullptr,
                       &nodes));
  CHECK(nodes == 2);
  OK(r::GraphInstantiate(&exec, events.graph));
  OK(r::GraphLaunch(exec, a));
  OK(r::StreamSynchronize(a));
  OK(r::GraphExecDestroy(exec));
  OK(r::GraphDestroy(events.graph));
  OK(r::Free(x));
  OK(r::Free(y));
  OK(r::EventDestroy(ready));
  OK(r::EventDestroy(done));
  OK(r::StreamBeginCapture(
      a, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
  CHECK(r::StreamSynchronize(a) != r::kSuccess);
  const auto bad = r::StreamEndCaptureChecked(a);
  CHECK(bad.status == cudaErrorStreamCaptureInvalidated && !bad.graph);
  // DTK 26.04 retains Invalidated after EndCapture. Verify the native
  // state instead of declaring the stream detached after an error.
  cudaStreamCaptureStatus native;
  OK(cudaStreamIsCapturing(a, &native));
  CHECK((native == cudaStreamCaptureStatusInvalidated &&
         bad.state == r::CaptureState::Invalidated) ||
        (native == cudaStreamCaptureStatusNone &&
         bad.state == r::CaptureState::Detached));
  (void)r::GetLastError();
  OK(r::StreamBeginCapture(
      a, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
  const auto recovered = r::StreamEndCaptureChecked(a);
  CHECK(recovered.status == r::kSuccess &&
        recovered.state == r::CaptureState::Detached && recovered.graph);
  OK(r::GraphDestroy(recovered.graph));
  OK(r::StreamDestroy(a));
  OK(r::StreamDestroy(b));
  CHECK(join_after_replay() == 0);
  CHECK(external_stream_lifetime() == 0);
  if (count > 1) CHECK(cross_device_completion() == 0);
  CHECK(stress(count > 1 ? 2 : 1));
  std::cout << "devices " << count
            << " cross-stream and capture recovery passed\n";
}
