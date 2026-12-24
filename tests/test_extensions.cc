#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/reusable_memory_pool.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
#define CHECK(expr)                               \
  do {                                            \
    if (!(expr)) throw std::runtime_error(#expr); \
  } while (0)
#define OK(call)                                                          \
  do {                                                                    \
    const auto result_ = (call);                                          \
    if (result_ != r::kSuccess) {                                         \
      std::cerr << #call << " status " << static_cast<long long>(result_) \
                << '\n';                                                  \
      throw std::runtime_error(#call);                                    \
    }                                                                     \
  } while (0)

void Priorities(bool readback) {
#ifndef WITH_ASCEND
  CHECK(readback);
#endif
  int least = 0, greatest = 0;
  OK(r::DeviceGetStreamPriorityRange(&least, &greatest));
  CHECK(least != greatest);
  for (int p : {least, greatest}) {
    r::Stream s{};
    OK(r::StreamCreateWithPriority(&s, p));
    int got = -42;
    if (readback) {
      OK(r::StreamGetPriority(s, &got));
      CHECK(got == p);
    } else {
      CHECK(r::StreamGetPriority(s, &got) != r::kSuccess);
      CHECK(got == -42);
      OK(r::StreamSynchronize(s));
    }
    OK(r::StreamDestroy(s));
  }
  int high = std::max(least, greatest);
  if (high < std::numeric_limits<int>::max()) {
    r::Stream s{};
    CHECK(r::StreamCreateWithPriority(&s, high + 1) != r::kSuccess);
    CHECK(!s);
  }
}

void Events(r::Stream a, r::Stream b, void* p, void* q, std::size_t bytes) {
  r::Event begin{}, end{};
  OK(r::EventCreateWithFlags(&begin, 0));
  OK(r::EventCreate(&end));
  OK(r::EventRecordWithFlags(begin, a, 0));
  for (int i = 0; i < 32; ++i) {
    OK(r::MemsetAsync(p, i, bytes, a));
    OK(r::MemcpyAsync(q, p, bytes, r::kMemcpyDeviceToDevice, a));
  }
  OK(r::EventRecord(end, a));
  const auto ready = r::EventQuery(end);
  CHECK(ready == r::kSuccess || r::IsEventNotReady(ready));
  OK(r::StreamWaitEvent(b, end, 0));
  OK(r::EventSynchronize(end));
  OK(r::EventQuery(end));
  float ms = -1;
  OK(r::EventElapsedTime(&ms, begin, end));
  CHECK(std::isfinite(ms) && ms > 0);
  std::cout << "device elapsed ms " << ms << std::endl;
  OK(r::StreamSynchronize(b));
  OK(r::EventRecord(end, b));
  OK(r::EventSynchronize(end));
  OK(r::EventDestroy(end));
  OK(r::EventDestroy(begin));
}

void Replay(Device device, r::Stream stream, void* src, void* dst, void* other,
            std::size_t bytes) {
  const auto features = r::GetExtensionCapabilities();
  ExecutionContext ctx{device, stream, 42};
  CompletionQueue queue(ctx);
  auto capture = [&](void* from) {
    OK(r::StreamBeginCapture(
        stream, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
    r::CaptureState state{};
    OK(r::StreamGetCaptureState(stream, &state));
    CHECK(state == r::CaptureState::Active);
    bool called = false, rejected = false;
    try {
      queue.submit({}, [&] { called = true; });
    } catch (const std::logic_error&) {
      rejected = true;
    }
    CHECK(rejected && !called);
    OK(r::MemcpyAsync(dst, from, bytes, r::kMemcpyDeviceToDevice, stream));
    auto end = r::StreamEndCaptureChecked(stream);
    CHECK(end.status == r::kSuccess && end.state == r::CaptureState::Detached &&
          end.graph);
    OK(r::StreamGetCaptureState(stream, &state));
    CHECK(state == r::CaptureState::Detached);
    return end.graph;
  };
  OK(r::MemsetAsync(src, 17, bytes, stream));
  OK(r::MemsetAsync(other, 34, bytes, stream));
  OK(r::StreamSynchronize(stream));
  auto graph = capture(src);
  r::GraphExec exec{};
  OK(r::GraphInstantiate(&exec, graph));
  auto verify = [&](unsigned char value) {
    OK(r::GraphLaunch(exec, stream));
    OK(r::StreamSynchronize(stream));
    std::array<unsigned char, 64> out{};
    OK(r::Memcpy(out.data(), dst, out.size(), r::kMemcpyDeviceToHost));
    for (auto x : out) CHECK(x == value);
  };
  verify(17);
  auto next = capture(other);
  if (features.graph_exec_update) {
    OK(r::GraphExecUpdate(exec, next));
    verify(34);
  } else {
    CHECK(r::GraphExecUpdate(exec, next) != r::kSuccess);
    verify(17);
  }
  OK(r::GraphExecDestroy(exec));
  OK(r::GraphDestroy(next));
  OK(r::GraphDestroy(graph));
  queue.drain();
  auto managed = CapturedGraph::capture(ctx, {}, [&] {
    OK(r::MemcpyAsync(dst, src, bytes, r::kMemcpyDeviceToDevice, stream));
  });
  auto stale = ctx;
  ++stale.generation;
  bool rejected = false;
  try {
    managed.launch(stale);
  } catch (const std::logic_error&) {
    rejected = true;
  }
  CHECK(rejected);
  managed.launch(ctx);
  OK(r::StreamSynchronize(stream));
}
}  // namespace

int main() {
  const auto type = r::generated_detail::kDefaultDeviceType;
  if (int status = test::ProbeDevices(type)) return status;
  const Device device{type, 0};
  DeviceGuard guard(type, 0, true);
  const auto caps = capabilities(device);
  const auto features = r::GetExtensionCapabilities();
  CHECK(caps.device_available && caps.device_synchronize && caps.events);
  CHECK(features.host_allocation);
  CHECK(!caps.graph || features.capture_query);
  CHECK(!features.stream_context || features.current_context);
  CHECK(caps.stream_priority == features.stream_priority);
  CHECK(caps.async_allocation == features.async_allocation);
#ifndef WITH_ASCEND
  CHECK(caps.graph && caps.stream_priority);
  CHECK(features.stream_id && features.stream_query && features.last_error);
#endif
  CHECK(features.event_create_flags);
  CHECK(features.event_record_flags == (type != Device::Type::kAscend));
  CHECK(features.event_wait_flags == (type != Device::Type::kAscend));
  CHECK(caps.graph_task_update == features.graph_task_update);
  if (features.stream_priority) Priorities(features.stream_priority_readback);
  r::Stream a{}, b{};
  OK(r::StreamCreate(&a));
  OK(r::StreamCreate(&b));
  unsigned long long first = 0, second = 0;
  if (features.stream_id) {
    OK(r::StreamGetId(a, &first));
    OK(r::StreamGetId(b, &second));
    CHECK(first != second);
  } else {
    CHECK(r::StreamGetId(a, &first) != r::kSuccess);
  }
  const auto context = r::CurrentGraphContext(a);
  CHECK(context.valid() == features.current_context);
  if (context.valid()) CHECK(context.matches(r::CurrentGraphContext(b)));
  CHECK((context.scope == r::GraphContext::Scope::Native) ==
        features.stream_context);
  if (features.stream_query) {
    OK(r::StreamQuery(a));
  } else {
    CHECK(r::StreamQuery(a) != r::kSuccess);
  }
  CHECK(r::StreamGetCaptureState(a, nullptr) != r::kSuccess);
  if (!features.graph_task_update)
    CHECK(r::GraphTaskGroupBegin(a) != r::kSuccess);
  constexpr std::size_t bytes = 1 << 20;
  void *src = nullptr, *dst = nullptr, *other = nullptr;
  OK(r::Malloc(&src, bytes));
  OK(r::Malloc(&dst, bytes));
  OK(r::Malloc(&other, bytes));
  Events(a, b, src, dst, bytes);
  if (caps.graph) Replay(device, a, src, dst, other, bytes);
  OK(r::Free(src));
  OK(r::Free(dst));
  OK(r::Free(other));
  OK(r::StreamDestroy(a));
  OK(r::StreamDestroy(b));
  if (caps.graph) {
    ReusableMemoryPool pool(device, MemoryPoolPolicy::OnDemand);
    auto s = pool.stream();
    auto* p = pool.allocate(256);
    pool.deallocate(p);
    OK(r::StreamBeginCapture(
        s, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
    bool rejected = false;
    try {
      (void)pool.allocate(1048576);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    CHECK(rejected);
    auto* reuse = pool.allocate(256);
    CHECK(reuse == p);
    OK(r::MemsetAsync(reuse, 1, 256, s));
    const auto result = r::StreamEndCaptureChecked(s);
    CHECK(result.status == r::kSuccess && result.graph);
    OK(r::GraphDestroy(result.graph));
    pool.deallocate(reuse);
  }
  std::cout << "runtime extension checks passed" << std::endl;
}
