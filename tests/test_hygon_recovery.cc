#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <infini/rt.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <thread>

#include "../src/extension_capabilities.h"
#include "../src/reclamation.h"
#include "device_probe.h"

namespace {
namespace r = infini::rt::runtime;
#define CHECK(expr)                                           \
  do {                                                        \
    if (!(expr)) {                                            \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
      std::abort();                                           \
    }                                                         \
  } while (false)
#define OK(call) CHECK(static_cast<int>(call) == 0)

thread_local bool hide_driver = false;
thread_local const char* partial_driver = nullptr;
thread_local bool hide_retain = false;
thread_local int retain_queries = 0;
thread_local bool fail_table = false;
thread_local int launches = 0;
thread_local cudaStream_t watched = nullptr;
thread_local int attempts = 0;
thread_local int failures = 0;
thread_local bool fail_capture = false;
}  // namespace

// Bind InfiniRT to its immediate-marker fallback without replacing the SDK.
extern "C" void* dlopen(const char* name, int flags) noexcept {
  if (hide_driver && name && std::strcmp(name, "libcuda.so.1") == 0) {
    if (!partial_driver) return nullptr;
    name = partial_driver;
  }
  static auto open =
      reinterpret_cast<decltype(&dlopen)>(dlsym(RTLD_NEXT, "dlopen"));
  CHECK(open);
  return open(name, flags);
}

extern "C" cudaError_t cudaGetDriverEntryPoint(
    const char* name, void** fn, unsigned long long flags,
    cudaDriverEntryPointQueryResult* result) {
  if (std::strcmp(name, "cuDevicePrimaryCtxRetain") == 0) {
    ++retain_queries;
    if (hide_retain) return cudaErrorNotSupported;
  }
  static auto get = reinterpret_cast<decltype(&cudaGetDriverEntryPoint)>(
      dlsym(RTLD_NEXT, "cudaGetDriverEntryPoint"));
  CHECK(get);
  return get(name, fn, flags, result);
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  if (fail_table) {
    fail_table = false;
    return nullptr;
  }
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}

extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t exec,
                                       cudaStream_t stream) {
  static auto launch = reinterpret_cast<decltype(&cudaGraphLaunch)>(
      dlsym(RTLD_NEXT, "cudaGraphLaunch"));
  CHECK(launch);
  ++launches;
  return launch(exec, stream);
}

extern "C" cudaError_t cudaStreamIsCapturing(cudaStream_t stream,
                                             cudaStreamCaptureStatus* state) {
  if (watched && watched == stream && fail_capture) {
    fail_capture = false;
    return cudaErrorUnknown;
  }
  static auto query = reinterpret_cast<decltype(&cudaStreamIsCapturing)>(
      dlsym(RTLD_NEXT, "cudaStreamIsCapturing"));
  CHECK(query);
  return query(stream, state);
}

extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  static auto record = reinterpret_cast<decltype(&cudaEventRecord)>(
      dlsym(RTLD_NEXT, "cudaEventRecord"));
  CHECK(record);
  if (watched && stream == watched) {
    ++attempts;
    if (failures) {
      --failures;
      return cudaErrorMemoryAllocation;
    }
  }
  return record(event, stream);
}

namespace {
struct Replay {
  cudaStream_t stream{};
  void* data{};
  r::Graph graph{};
  r::GraphExec exec{};

  explicit Replay(unsigned flags) {
    OK(cudaStreamCreateWithFlags(&stream, flags));
    OK(r::Malloc(&data, 64));
    OK(r::StreamBeginCapture(
        stream, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
    OK(r::MemsetAsync(data, 77, 64, stream));
    OK(r::StreamEndCapture(stream, &graph));
    OK(r::GraphInstantiate(&exec, graph));
  }
  ~Replay() {
    OK(r::GraphExecDestroy(exec));
    OK(r::GraphDestroy(graph));
    OK(r::Free(data));
    if (stream) OK(r::StreamDestroy(stream));
  }
};

void retry_initialization(Replay& a, Replay& b) {
  fail_table = true;
  CHECK(r::GraphLaunch(a.exec, a.stream) == cudaErrorMemoryAllocation);
  CHECK(!fail_table && !launches);

  // Race two callers after the failed initialization. Each should submit
  // exactly its own work once, without replaying the rejected launch.
  std::atomic<int> ready{0};
  auto submit = [&](Replay& replay) {
    infini::rt::set_runtime_device_type(infini::rt::Device::Type::kHygon);
    OK(r::SetDevice(0));
    ++ready;
    while (ready.load() < 2) std::this_thread::yield();
    OK(r::GraphLaunch(replay.exec, replay.stream));
    CHECK(launches == 1);
    OK(r::StreamSynchronize(replay.stream));
  };
  std::thread other([&] { submit(b); });
  submit(a);
  other.join();
}

void check_unmarked_query() {
  // Native completion alone cannot retire either a pending graph or a
  // failed tail. A managed poll must leave the next marker to its owner.
  OK(cudaStreamSynchronize(watched));
  OK(cudaStreamQuery(watched));
  const int before = attempts;
  CHECK(r::QueryWithoutGraphMarker(watched) == cudaErrorNotReady);
  CHECK(attempts == before);
}

void unrelated_retry(Replay& replay, int device) {
  using namespace infini::rt;
  OK(r::SetDevice(device));
  r::Stream stream{};
  OK(r::StreamCreate(&stream));
  {
    CompletionQueue queue({Device(Device::Type::kHygon, device), stream, 1});
    auto owner = std::make_shared<int>(1);
    Resources resources;
    resources.hold(owner);
    queue.submit(std::move(resources), [] {});
    OK(r::StreamSynchronize(stream));
    CHECK(owner.use_count() == 2);
    OK(r::SetDevice(0));
    watched = replay.stream;
    failures = 1;
    attempts = 0;
    CHECK(r::GraphLaunch(replay.exec, watched) == cudaErrorMemoryAllocation);
    check_unmarked_query();
    OK(r::SetDevice(device));
    OK(r::QueryWithoutGraphMarker(stream));
    {
      detail::PhysicalPhase physical;
      queue.poll();
      CHECK(owner.use_count() == 1);
    }
    queue.drain();
  }
  OK(r::StreamDestroy(stream));
  OK(r::SetDevice(0));
  check_unmarked_query();
  OK(r::StreamSynchronize(watched));
  CHECK(attempts == 2);
  watched = nullptr;
}

void retry_marker(Replay& replay, bool blocking, bool device_sync) {
  void* unrelated{};
  OK(r::Malloc(&unrelated, 64));
  OK(r::Memset(unrelated, 36, 64));
  OK(r::Memset(replay.data, 0, 64));
  OK(r::DeviceSynchronize());

  watched = replay.stream;
  attempts = launches = 0;
  failures = 2;
  CHECK(r::GraphLaunch(replay.exec, watched) == cudaErrorMemoryAllocation);
  CHECK(attempts == 1 && launches == 1);
  check_unmarked_query();
  unsigned char value = 0;
  if (blocking) {
    CHECK(r::StreamSynchronize(nullptr) == cudaErrorMemoryAllocation);
    OK(r::StreamSynchronize(cudaStreamLegacy));
  } else {
    OK(r::StreamSynchronize(nullptr));
    OK(r::StreamSynchronize(cudaStreamLegacy));
    OK(r::Memcpy(&value, unrelated, 1, r::kMemcpyDeviceToHost));
    CHECK(value == 36 && attempts == 1 && failures == 1);
    auto sync = [&] {
      return device_sync ? r::DeviceSynchronize()
                         : r::StreamSynchronize(watched);
    };
    CHECK(sync() == cudaErrorMemoryAllocation);
    OK(sync());
  }
  CHECK(attempts == 3 && !failures);
  OK(r::DeviceSynchronize());
  OK(r::StreamSynchronize(watched));
  OK(r::QueryWithoutGraphMarker(watched));
  CHECK(attempts == 3 && launches == 1);
  OK(r::Memcpy(&value, replay.data, 1, r::kMemcpyDeviceToHost));
  CHECK(value == 77);
  watched = nullptr;
  OK(r::Free(unrelated));
}

void return_after_event(bool flags) {
  Replay replay(cudaStreamNonBlocking);
  watched = replay.stream;
  attempts = launches = 0;
  failures = 2;
  CHECK(r::GraphLaunch(replay.exec, watched) == cudaErrorMemoryAllocation);
  r::Event event{};
  OK(r::EventCreate(&event));
  fail_capture = true;
  CHECK(r::StreamQuery(watched) == cudaErrorUnknown);
  CHECK(!fail_capture && attempts == 1);
  fail_capture = true;
  CHECK(r::EventRecord(event, watched) == cudaErrorUnknown);
  CHECK(!fail_capture && attempts == 1);
  CHECK(r::EventRecord(event, watched) == cudaErrorMemoryAllocation);
  CHECK(attempts == 2 && launches == 1);
  if (flags)
    OK(r::EventRecordWithFlags(event, watched, 0));
  else
    OK(r::EventRecord(event, watched));
  OK(r::EventSynchronize(event));
  OK(r::EventDestroy(event));
  OK(cudaStreamDestroy(watched));
  replay.stream = watched = nullptr;
  for (int i = 0; i < 3; ++i) {
    OK(r::DeviceSynchronize());
    OK(r::StreamSynchronize(nullptr));
    unsigned char value = 0;
    OK(r::Memcpy(&value, replay.data, 1, r::kMemcpyDeviceToHost));
    CHECK(value == 77 && launches == 1);
  }
}

void captured_retry(Replay& replay) {
  r::Event ready{}, done{};
  r::Stream root{};
  OK(r::StreamCreate(&root));
  OK(r::EventCreate(&ready));
  OK(r::EventCreate(&done));
  watched = replay.stream;
  attempts = launches = 0;
  failures = 1;
  CHECK(r::GraphLaunch(replay.exec, watched) == cudaErrorMemoryAllocation);
  OK(r::StreamBeginCapture(
      root, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
  OK(r::EventRecord(ready, root));
  OK(r::StreamWaitEvent(watched, ready, 0));
  OK(r::MemsetAsync(replay.data, 88, 64, watched));
  OK(r::EventRecord(done, watched));
  OK(r::StreamWaitEvent(root, done, 0));
  CHECK(r::StreamSynchronize(watched) == cudaErrorStreamCaptureUnsupported);
  CHECK(attempts == 2);
  const auto capture = r::StreamEndCaptureChecked(root);
  OK(capture.status);
  OK(r::StreamSynchronize(watched));
  CHECK(attempts == 3);
  OK(r::DeviceSynchronize());
  CHECK(attempts == 3 && launches == 1);
  watched = nullptr;
  OK(r::GraphDestroy(capture.graph));
  OK(r::EventDestroy(ready));
  OK(r::EventDestroy(done));
  OK(r::StreamDestroy(root));
}

void partial_primary() {
  CUdevice device{};
  CUcontext primary{}, popped{};
  OK(cuDeviceGet(&device, 0));
  OK(cuDevicePrimaryCtxRetain(&primary, device));
  {
    Replay replay(cudaStreamNonBlocking);
    const infini::rt::Device gpu(infini::rt::Device::Type::kHygon, 0);
    if (!r::CurrentGraphContext(replay.stream).valid()) {
      CHECK(hide_retain);
      bool rejected = false;
      try {
        infini::rt::MultiStreamMemoryPool pool(
            gpu, {infini::rt::MemoryPoolPolicy::OnDemand});
      } catch (const std::runtime_error&) {
        rejected = true;
      }
      CHECK(rejected);
    }
    void* unrelated{};
    OK(r::Malloc(&unrelated, 64));
    OK(r::Memset(unrelated, 36, 64));
    OK(r::DeviceSynchronize());
    OK(cuCtxPushCurrent(primary));
    {
      infini::rt::MultiStreamMemoryPool pool(
          gpu, {infini::rt::MemoryPoolPolicy::OnDemand});
      pool.release(pool.allocate(4096, replay.stream));
      pool.trim();
    }
    watched = replay.stream;
    attempts = launches = 0;
    OK(r::GraphLaunch(replay.exec, watched));
    CHECK(launches == 1 && attempts == (hide_retain ? 1 : 0));
    if (!hide_retain) check_unmarked_query();
    OK(cuCtxPopCurrent(&popped));
    CHECK(popped == primary);
    unsigned char value = 0;
    OK(r::StreamSynchronize(nullptr));
    OK(r::StreamSynchronize(cudaStreamLegacy));
    OK(r::Memcpy(&value, unrelated, 1, r::kMemcpyDeviceToHost));
    CHECK(value == 36 && attempts == (hide_retain ? 1 : 0));
    OK(r::DeviceSynchronize());
    OK(r::StreamSynchronize(watched));
    CHECK(attempts == 1 && launches == 1);
    OK(r::Free(unrelated));
    watched = nullptr;
    if (hide_retain) {
      retry_marker(replay, false, false);
      retry_marker(replay, false, true);
      return_after_event(false);
    } else {
      CHECK(r::CurrentGraphContext(replay.stream).context == primary);
    }
  }
  OK(cuDevicePrimaryCtxRelease(device));
}
}  // namespace

int main(int argc, char** argv) {
  constexpr auto type = infini::rt::Device::Type::kHygon;
  int devices;
  if (int status = infini::rt::test::ProbeDevices(type, devices)) return status;
  infini::rt::set_runtime_device_type(type);
  OK(cuInit(0));
  OK(r::SetDevice(0));
  if (argc == 3) {
    partial_driver = argv[1];
    hide_retain = std::strcmp(argv[2], "missing") == 0;
    hide_driver = true;
    CHECK(r::GetExtensionCapabilities().stream_context);
    hide_driver = false;
    CHECK(retain_queries == 1);
    partial_primary();
    return 0;
  }
  hide_driver = true;
  CHECK(!r::GetExtensionCapabilities().current_context);
  hide_driver = false;
  Replay a(cudaStreamNonBlocking), b(cudaStreamDefault);
  retry_initialization(a, b);
  unrelated_retry(a, 0);
  if (devices > 1) unrelated_retry(a, 1);
  retry_marker(a, false, false);
  retry_marker(a, false, true);
  retry_marker(b, true, false);
  captured_retry(a);
  return_after_event(false);
  return_after_event(true);
}
