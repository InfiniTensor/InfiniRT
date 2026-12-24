#include <infini/rt.h>
#include <infini/rt/extensions.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>

#include "device_probe.h"

namespace {

namespace rt = infini::rt::runtime;
using Native = rt::Runtime<infini::rt::Device::Type::kCambricon>;
constexpr std::size_t kBytes = 1024;

void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void Success(rt::Error error) {
  if (error != rt::kSuccess) throw std::runtime_error(cnrtGetErrorStr(error));
}

void CheckState(rt::Stream stream, rt::CaptureState expected) {
  rt::CaptureState state{};
  Success(rt::StreamGetCaptureState(stream, &state));
  Check(state == expected, "Unexpected queue capture state");
}

rt::Graph Finish(rt::Stream stream) {
  const auto result = rt::StreamEndCaptureChecked(stream);
  Success(result.status);
  Check(result.graph && result.state == rt::CaptureState::Detached,
        "Capture did not detach with a graph");
  return result.graph;
}

void CheckBytes(void* ptr, unsigned char value) {
  std::array<unsigned char, kBytes> bytes{};
  Success(rt::Memcpy(bytes.data(), ptr, kBytes, rt::kMemcpyDeviceToHost));
  Check(std::all_of(bytes.begin(), bytes.end(),
                    [value](unsigned char b) { return b == value; }),
        "Wrong bytes after queue synchronization");
}

void CheckPendingStream(rt::Stream stream) {
  // Hold the queue until the host has queried it, without assuming copy
  // latency.
  std::atomic<bool> release{false};
  auto wait = [](void* ptr) {
    auto& ready = *static_cast<std::atomic<bool>*>(ptr);
    const auto limit =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!ready.load() && std::chrono::steady_clock::now() < limit)
      std::this_thread::yield();
  };
  Success(cnrtInvokeHostFunc(stream, wait, &release));
  const auto pending = rt::StreamQuery(stream);
  release.store(true);
  Success(rt::StreamSynchronize(stream));
  Check(rt::IsEventNotReady(pending), "Busy queue did not report not-ready");
  Success(rt::StreamQuery(stream));
  Success(rt::PeekAtLastError());
}

void CheckOrderedMemory(rt::Stream producer, rt::Stream consumer,
                        rt::Event ready) {
  void *device = nullptr, *host = nullptr;
  Success(rt::MallocHost(&host, kBytes));
  Success(rt::MallocAsync(&device, kBytes, producer));
  Success(rt::MemsetAsync(device, 23, kBytes, producer));
  Success(rt::EventRecordWithFlags(ready, producer, 0));
  Success(rt::StreamWaitEvent(consumer, ready, 0));
  Success(
      rt::MemcpyAsync(host, device, kBytes, rt::kMemcpyDeviceToHost, consumer));
  Success(rt::FreeAsync(device, consumer));
  Success(rt::DeviceSynchronize());
  Success(rt::StreamQuery(consumer));
  auto* bytes = static_cast<unsigned char*>(host);
  Check(std::all_of(bytes, bytes + kBytes,
                    [](unsigned char b) { return b == 23; }),
        "Ordered allocation was not visible to the consumer");
  Success(rt::FreeHost(host));
}

constexpr auto kMode = rt::StreamCaptureMode::kStreamCaptureModeRelaxed;

void CheckCapturedEvents(rt::Stream a, rt::Stream b, rt::Event ready, void* src,
                         void* dst) {
  rt::Event done = nullptr;
  Success(rt::EventCreateWithFlags(&done, CNRT_NOTIFIER_DISABLE_TIMING));
  Success(rt::StreamBeginCapture(a, kMode));
  Success(rt::MemsetAsync(src, 63, kBytes, a));
  Success(rt::EventRecord(ready, a));
  Success(rt::StreamWaitEvent(b, ready, 0));
  CheckState(b, rt::CaptureState::Active);
  Success(rt::MemcpyAsync(dst, src, kBytes, rt::kMemcpyDeviceToDevice, b));
  Success(rt::EventRecord(done, b));
  Success(rt::StreamWaitEvent(a, done, 0));
  auto graph = Finish(a);
  rt::GraphExec exec = nullptr;
  Success(rt::GraphInstantiate(&exec, graph));
  Success(rt::GraphLaunch(exec, a));
  Success(rt::StreamSynchronize(a));
  CheckBytes(dst, 63);
  Success(rt::GraphExecDestroy(exec));
  Success(rt::GraphDestroy(graph));

  // EXTERNAL creates real notifier nodes, rather than just dependency edges.
  Success(rt::StreamBeginCapture(a, kMode));
  Success(rt::EventRecordWithFlags(done, a, CNRT_NOTIFIER_PLACE_EXTERNAL));
  Success(rt::StreamWaitEvent(a, done, CNRT_NOTIFIER_WAIT_EXTERNAL));
  graph = Finish(a);
  std::size_t nodes = 0;
  Success(cnrtTaskTopoGetNodes(static_cast<cnrtTaskTopo_t>(graph), nullptr,
                               &nodes));
  Check(nodes == 2, "Missing external notifier nodes");
  Success(rt::GraphInstantiate(&exec, graph));
  Success(rt::GraphLaunch(exec, a));
  Success(rt::StreamSynchronize(a));
  Success(rt::GraphExecDestroy(exec));
  Success(rt::GraphDestroy(graph));
  Success(rt::EventDestroy(done));
}

void CheckUpdate(rt::Stream stream, void* dst) {
  const auto record = [&](int value, bool extra) {
    Success(rt::StreamBeginCapture(stream, kMode));
    Success(rt::MemsetAsync(dst, value, kBytes, stream));
    if (extra) Success(rt::MemsetAsync(dst, 0, kBytes, stream));
    return Finish(stream);
  };
  const auto first = record(21, false);
  const auto second = record(42, false);
  const auto changed = record(60, true);
  rt::GraphExec exec = nullptr;
  Success(rt::GraphInstantiate(&exec, first));
  const auto launch = [&](unsigned char expected) {
    Success(rt::MemsetAsync(dst, 0, kBytes, stream));
    Success(rt::GraphLaunch(exec, stream));
    Success(rt::StreamSynchronize(stream));
    CheckBytes(dst, expected);
  };
  launch(21);
  Success(rt::GraphExecUpdate(exec, second));
  launch(42);
  const auto error = rt::GraphExecUpdate(exec, changed);
  Check(error == cnrtErrorTaskTopoEntityUpdateFailure,
        "Topology change did not report a native update failure");
  Check(rt::PeekAtLastError() == error && rt::GetLastError() == error &&
            rt::PeekAtLastError() == rt::kSuccess,
        "Peek should preserve and get should consume the native error");
  launch(42);
  Success(rt::GraphExecDestroy(exec));
  for (auto graph : {first, second, changed}) Success(rt::GraphDestroy(graph));
}

void CheckRecovery(rt::Stream stream) {
  Success(rt::StreamBeginCapture(stream, kMode));
  Check(rt::StreamSynchronize(stream) == cnrtErrorQueueCaptureUnsupported,
        "Synchronizing during capture should fail");
  CheckState(stream, rt::CaptureState::Invalidated);
  const auto failed = rt::StreamEndCaptureChecked(stream);
  Check(failed.status == cnrtErrorQueueCaptureInvalidated && !failed.graph &&
            failed.state == rt::CaptureState::Detached,
        "Invalidated queue did not detach after failed end capture");
  Check(rt::GetLastError() == failed.status, "Lost end-capture error");
}

void CheckSecondDevice(rt::Stream first, rt::Event event) {
  int supported = 0;
  Success(cnrtDeviceGetAttribute(&supported,
                                 cnrtAttrMultiCtxNotifierWaitSupported, 1));
  Success(rt::EventRecord(event, first));
  Success(rt::SetDevice(1));
  rt::Stream second = nullptr;
  Success(rt::StreamCreate(&second));
  if (Native::SupportsStreamContext()) {
    Check(!rt::CurrentGraphContext(first).valid(),
          "A foreign stream must not match the current context");
    Check(rt::CurrentGraphContext(second).valid(),
          "Second queue did not match its owner");
  }
  if (supported) {
    Success(rt::StreamWaitEvent(second, event, 0));
    Success(rt::StreamSynchronize(second));
    Success(rt::EventQuery(event));
    std::puts("PASS cross-device notifier wait");
  }
  Success(rt::StreamDestroy(second));
  Success(rt::SetDevice(0));
}

int Run() {
  infini::rt::set_runtime_device_type(Native::kDeviceType);
  int count;
  const int status = infini::rt::test::ProbeDevices(Native::kDeviceType, count);
#ifdef INFINI_RT_TEST_REQUIRE_CAMBRICON_POOL
  Check(status == 0, "CNRT memory pool test requires a device");
#endif
  if (status) return status;
  Success(rt::SetDevice(0));
  cnrtMemPool_t pool = nullptr;
  Success(cnrtDeviceGetMemPool(&pool, 0));
  const auto caps = rt::GetExtensionCapabilities();
  Check(caps.async_allocation == (pool != nullptr),
        "Async allocation disagrees with the device memory pool");
#ifdef INFINI_RT_TEST_REQUIRE_CAMBRICON_POOL
  Check(pool != nullptr, "Expected a CNRT device memory pool");
#endif
  Check(caps.stream_id && caps.stream_query && caps.capture_query &&
            caps.event_record_flags && caps.last_error &&
            caps.graph_exec_update && caps.host_allocation,
        "Missing CNRT extensions");
  int least = 0, greatest = 0, actual = 0;
  Success(rt::DeviceGetStreamPriorityRange(&least, &greatest));
  rt::Stream a = nullptr, b = nullptr;
  Success(rt::StreamCreateWithPriority(&a, greatest));
  Success(rt::StreamCreateWithPriority(&b, least));
  Success(rt::StreamGetPriority(a, &actual));
  Check(actual == greatest, "Wrong high priority");
  Success(rt::StreamGetPriority(b, &actual));
  Check(actual == least, "Wrong low priority");
  unsigned long long id_a = 0, id_b = 0, repeated = 0;
  Success(rt::StreamGetId(a, &id_a));
  Success(rt::StreamGetId(b, &id_b));
  Success(rt::StreamGetId(a, &repeated));
  Check(id_a != id_b && id_a == repeated, "Queue IDs are not unique/stable");
  if (caps.stream_context) {
    const auto ctx = rt::CurrentGraphContext(a);
    Check(ctx.scope == rt::GraphContext::Scope::Native && ctx.context &&
              ctx.matches(rt::CurrentGraphContext(b)),
          "Queues on the same device should share the current context");
  }
  std::printf("priorities %d/%d ids %llu/%llu stream_context %d\n", least,
              greatest, id_a, id_b, static_cast<int>(caps.stream_context));
  rt::Event ready = nullptr;
  Success(rt::EventCreateWithFlags(
      &ready, CNRT_NOTIFIER_SYNC_WAIT | CNRT_NOTIFIER_DISABLE_TIMING));
  CheckPendingStream(a);
  // The shared allocator orders slices even without a native CNRT pool.
  CheckOrderedMemory(a, b, ready);
  CheckRecovery(a);
  void *src = nullptr, *dst = nullptr;
  Success(rt::Malloc(&src, kBytes));
  Success(rt::Malloc(&dst, kBytes));
  CheckCapturedEvents(a, b, ready, src, dst);
  CheckUpdate(a, dst);
  if (count > 1) CheckSecondDevice(a, ready);
  Success(rt::EventDestroy(ready));
  // A deliberately invalidated capture can leave cnrtSyncDevice reporting
  // the original error even after the recording queue has detached. Free
  // must retain ownership on that failure. Both streams have finished, so
  // we can retry with a narrower completion boundary.
  const auto released = rt::Free(src);
  if (released == cnrtErrorQueueCaptureUnsupported) {
    Check(rt::GetLastError() == released, "Lost device synchronization error");
    Success(rt::FreeAsync(src, a));
  } else {
    Success(released);
  }
  Success(rt::FreeAsync(dst, a));
  Success(rt::StreamSynchronize(a));
  Success(rt::StreamDestroy(b));
  Success(rt::StreamDestroy(a));
  return 0;
}

}  // namespace

int main() {
  try {
    return Run();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Cambricon extension test failed: %s\n", error.what());
    return 1;
  }
}
