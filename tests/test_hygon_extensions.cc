#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>

#include <chrono>
#include <iostream>
#include <thread>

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
}  // namespace
int main() {
  auto type = Device::Type::kHygon;
  DeviceGuard guard(type, 0, true);
  int count = 0;
  OK(r::GetDeviceCount(&count));
  CHECK(r::GetExtensionCapabilities().graph_exec_update);
  CHECK(r::GetExtensionCapabilities().stream_context);
  r::Stream a{}, b{};
  OK(r::StreamCreate(&a));
  OK(r::StreamCreate(&b));
  CHECK(r::SetDevice(count) != r::kSuccess);
  CHECK(r::PeekAtLastError() != r::kSuccess);
  CHECK(r::GetLastError() != r::kSuccess);
  OK(r::PeekAtLastError());
  r::Event ready{}, done{};
  OK(r::EventCreateWithFlags(&ready, cudaEventDisableTiming));
  OK(r::EventCreateWithFlags(&done, cudaEventBlockingSync));
  OK(cudaLaunchHostFunc(
      a,
      [](void *) {
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
      },
      nullptr));
  OK(r::EventRecord(ready, a));
  CHECK(r::IsEventNotReady(r::StreamQuery(a)));
  CHECK(r::IsEventNotReady(r::EventQuery(ready)));
  OK(r::StreamWaitEvent(b, ready, 0));
  OK(r::StreamSynchronize(b));
  OK(r::StreamQuery(a));
  if (count > 1) {
    DeviceGuard other(type, 1, true);
    CHECK(!r::CurrentGraphContext(a).valid());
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
  std::cout << "devices " << count
            << " cross-stream and capture recovery passed\n";
}
