#include <infini/rt.h>
#include <mcr/mc_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <thread>

#include "../src/native_memory.h"

namespace {
namespace rt = infini::rt::runtime;
using State = rt::CaptureState;
constexpr auto kThreadLocal =
    rt::StreamCaptureMode::kStreamCaptureModeThreadLocal;

void Check(bool ok, const char* expression, int line) {
  if (ok) return;
  std::cerr << "MetaX check failed at line " << line << " (" << expression
            << ")\n";
  std::exit(EXIT_FAILURE);
}
#define CHECK_METAX(expr) Check((expr), #expr, __LINE__)
#define MACA_OK(expr) CHECK_METAX((expr) == mcSuccess)

void CheckState(rt::Stream stream, State expected) {
  State actual = State::Unknown;
  MACA_OK(rt::StreamGetCaptureState(stream, &actual));
  CHECK_METAX(actual == expected);
}

void CheckAllocationError() {
  std::size_t available = 0, total = 0;
  MACA_OK(mcMemGetInfo(&available, &total));
  MACA_OK(rt::PeekAtLastError());
  void* ptr = nullptr;
  // An Arena miss reports capacity exhaustion without poisoning the SDK.
  CHECK_METAX(rt::Malloc(&ptr, total + 4096) == mcErrorMemoryAllocation);
  CHECK_METAX(!ptr && mcPeekAtLastError() == mcSuccess);
  CHECK_METAX(rt::NativeMalloc(&ptr, total + 4096) == mcErrorMemoryAllocation);
  CHECK_METAX(!ptr && mcPeekAtLastError() == mcErrorMemoryAllocation);
  CHECK_METAX(rt::PeekAtLastError() == mcErrorMemoryAllocation);
  MACA_OK(rt::Malloc(&ptr, 4096));
  CHECK_METAX(ptr && rt::GetLastError() == mcErrorMemoryAllocation);
  MACA_OK(mcPeekAtLastError());
  MACA_OK(rt::Free(ptr));
}

void CheckStreams(rt::Stream first, rt::Stream second) {
  unsigned long long id = 0, other = 0, original = 0;
  MACA_OK(rt::StreamGetId(first, &id));
  MACA_OK(mcStreamGetId(first, &original));
  MACA_OK(rt::StreamGetId(second, &other));
  CHECK_METAX(id == original && id != other);
  int least = 0, greatest = 0;
  MACA_OK(rt::DeviceGetStreamPriorityRange(&least, &greatest));
  CHECK_METAX(greatest <= 0 && least >= 0);
  CHECK_METAX(rt::GetExtensionCapabilities().stream_priority ==
              (least != greatest));
  for (int requested : {least, greatest, 0}) {
    rt::Stream stream = nullptr;
    MACA_OK(rt::StreamCreateWithPriority(&stream, requested));
    int actual = 0;
    MACA_OK(rt::StreamGetPriority(stream, &actual));
    CHECK_METAX(actual == requested);
    MACA_OK(rt::StreamDestroy(stream));
  }
}

// Keep the producer pending while querying it. A deadline bounds callbacks
// even if the runtime unexpectedly blocks an enqueue on the host.
void WaitForRelease(void* data) {
  auto& state = *static_cast<std::atomic<int>*>(data);
  auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!state.load() && std::chrono::steady_clock::now() < end)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  state.store(state.load() == 1 ? 2 : -1);
}

void CheckWait(rt::Stream producer, int target) {
  const auto context = rt::CurrentGraphContext(producer);
  CHECK_METAX(context.scope == rt::GraphContext::Scope::Native);
  MACA_OK(rt::SetDevice(target));
  rt::Stream consumer = nullptr;
  MACA_OK(rt::StreamCreate(&consumer));
  const auto other = rt::CurrentGraphContext(producer);
  CHECK_METAX(target == 0 ? context.matches(other) : !other.valid());
  MACA_OK(rt::SetDevice(0));
  rt::Event event = nullptr;
  MACA_OK(rt::EventCreateWithFlags(&event,
                                   mcEventBlockingSync | mcEventDisableTiming));
  std::atomic<int> state{0};
  MACA_OK(mcLaunchHostFunc(producer, WaitForRelease, &state));
  MACA_OK(rt::EventRecord(event, producer));
  CHECK_METAX(rt::IsEventNotReady(rt::StreamQuery(producer)));
  CHECK_METAX(rt::IsEventNotReady(rt::EventQuery(event)));
  MACA_OK(rt::SetDevice(target));
  MACA_OK(rt::StreamWaitEvent(consumer, event, mcEventWaitDefault));
  CHECK_METAX(rt::IsEventNotReady(rt::StreamQuery(consumer)));
  state.store(1);
  MACA_OK(rt::StreamSynchronize(consumer));
  CHECK_METAX(state.load() == 2);
  MACA_OK(rt::StreamDestroy(consumer));
  MACA_OK(rt::SetDevice(0));
  MACA_OK(rt::EventQuery(event));
  MACA_OK(rt::StreamQuery(producer));
  MACA_OK(rt::EventDestroy(event));
}

void Replay(rt::GraphExec exec, rt::Stream stream, void* data, int expected) {
  MACA_OK(rt::GraphLaunch(exec, stream));
  MACA_OK(rt::StreamSynchronize(stream));
  unsigned char host[64]{};
  MACA_OK(rt::Memcpy(host, data, sizeof(host), rt::kMemcpyDeviceToHost));
  for (auto value : host) CHECK_METAX(value == expected);
}

void CheckCapture(rt::Stream first, rt::Stream second, void* data) {
  rt::Event fork = nullptr, join = nullptr;
  MACA_OK(rt::EventCreateWithFlags(&fork, mcEventDisableTiming));
  MACA_OK(rt::EventCreateWithFlags(&join, mcEventBlockingSync));
  CheckState(first, State::Detached);
  MACA_OK(rt::StreamBeginCapture(first, kThreadLocal));
  MACA_OK(rt::MemsetAsync(data, 7, 64, first));
  MACA_OK(rt::EventRecord(fork, first));
  MACA_OK(rt::StreamWaitEvent(second, fork, 0));
  CheckState(second, State::Active);
  MACA_OK(rt::MemsetAsync(data, 13, 64, second));

  MACA_OK(rt::EventRecord(join, second));
  MACA_OK(rt::StreamWaitEvent(first, join, 0));
  // A different thread cannot end a thread-local capture. The error
  // belongs to that thread, and the original thread can still finish it.
  std::thread wrong_thread([first] {
    infini::rt::set_runtime_device_type(infini::rt::Device::Type::kMetax);
    MACA_OK(rt::SetDevice(0));
    auto rejected = rt::StreamEndCaptureChecked(first);
    CHECK_METAX(rejected.status == mcErrorStreamCaptureWrongThread);
    CHECK_METAX(!rejected.graph && rejected.state == State::Active);
    CHECK_METAX(rt::PeekAtLastError() == mcErrorStreamCaptureWrongThread);
    CHECK_METAX(rt::GetLastError() == mcErrorStreamCaptureWrongThread);
    MACA_OK(rt::PeekAtLastError());
  });
  wrong_thread.join();
  MACA_OK(rt::PeekAtLastError());
  CheckState(first, State::Active);
  rt::Graph graph = nullptr;
  MACA_OK(rt::StreamEndCapture(first, &graph));
  CheckState(first, State::Detached);
  CheckState(second, State::Detached);
  rt::GraphExec exec = nullptr;
  MACA_OK(rt::GraphInstantiate(&exec, graph));
  Replay(exec, first, data, 13);
  MACA_OK(rt::GraphExecDestroy(exec));
  MACA_OK(rt::GraphDestroy(graph));

  MACA_OK(rt::StreamBeginCapture(first, kThreadLocal));
  MACA_OK(rt::MemsetAsync(data, 25, 64, first));
  MACA_OK(rt::EventRecordWithFlags(fork, first, mcEventRecordExternal));
  MACA_OK(rt::StreamWaitEvent(first, fork, mcEventWaitExternal));
  MACA_OK(rt::StreamEndCapture(first, &graph));
  std::size_t nodes = 0;
  MACA_OK(mcGraphGetNodes(static_cast<mcGraph_t>(graph), nullptr, &nodes));
  CHECK_METAX(nodes == 3);
  MACA_OK(rt::GraphInstantiate(&exec, graph));
  Replay(exec, first, data, 25);
  MACA_OK(rt::GraphExecDestroy(exec));
  MACA_OK(rt::GraphDestroy(graph));
  MACA_OK(rt::EventDestroy(fork));
  MACA_OK(rt::EventDestroy(join));
}

void CheckGraphUpdate(rt::Stream stream, void* data) {
  rt::GraphExec exec = nullptr;
  for (int value : {3, 11, 23}) {
    rt::Graph graph = nullptr;
    MACA_OK(rt::StreamBeginCapture(stream, kThreadLocal));
    MACA_OK(rt::MemsetAsync(data, value, 64, stream));
    if (value == 23) MACA_OK(rt::MemsetAsync(data, 27, 64, stream));
    MACA_OK(rt::StreamEndCapture(stream, &graph));
    if (!exec) {
      MACA_OK(rt::GraphInstantiate(&exec, graph));
    } else if (value == 23) {
      CHECK_METAX(rt::GraphExecUpdate(exec, graph) ==
                  mcErrorGraphExecUpdateFailure);
      CHECK_METAX(rt::GetLastError() == mcErrorGraphExecUpdateFailure);
    } else {
      MACA_OK(rt::GraphExecUpdate(exec, graph));
    }
    MACA_OK(rt::GraphDestroy(graph));
    MACA_OK(rt::MemsetAsync(data, 0, 64, stream));
    Replay(exec, stream, data, value == 23 ? 11 : value);
  }
  MACA_OK(rt::GraphExecDestroy(exec));
}
}  // namespace

int main() {
  infini::rt::set_runtime_device_type(infini::rt::Device::Type::kMetax);
  int count = 0;
  MACA_OK(rt::GetDeviceCount(&count));
  if (count == 0) {
    std::cout << "No MetaX devices available, skipping.\n";
    return 77;
  }
  MACA_OK(rt::SetDevice(0));
  CheckAllocationError();
  const auto caps = rt::GetExtensionCapabilities();
  int pools = 0;
  MACA_OK(
      mcDeviceGetAttribute(&pools, mcDeviceAttributeMemoryPoolsSupported, 0));
  using Backend = rt::generated_detail::DefaultErrorRuntime;
  static_assert(Backend::RequiresSynchronousAllocation(mcSuccess, 3050));
  static_assert(Backend::RequiresSynchronousAllocation(mcSuccess, 0));
  static_assert(
      Backend::RequiresSynchronousAllocation(mcErrorInvalidValue, 4000));
  static_assert(!Backend::RequiresSynchronousAllocation(mcSuccess, 4000));
  CHECK_METAX(caps.host_allocation &&
              caps.async_allocation ==
                  (!Backend::UseSynchronousAllocation() && pools != 0));
  CHECK_METAX(caps.current_context && caps.stream_context && caps.stream_id);
  CHECK_METAX(caps.stream_query && caps.capture_query && caps.last_error);
  CHECK_METAX(caps.graph_exec_update && !caps.graph_task_update);
  CHECK_METAX(caps.event_record_flags && rt::IsDeviceSynchronizeSupported());
  rt::Stream first = nullptr, second = nullptr;
  MACA_OK(rt::StreamCreate(&first));
  MACA_OK(rt::StreamCreate(&second));
  CheckStreams(first, second);
  CheckWait(first, 0);
  if (count > 1) CheckWait(first, 1);
  void* data = nullptr;
  MACA_OK(rt::Malloc(&data, 64));
  CheckCapture(first, second, data);
  CheckGraphUpdate(first, data);
  MACA_OK(rt::DeviceSynchronize());
  MACA_OK(rt::Free(data));
  MACA_OK(rt::StreamDestroy(first));
  MACA_OK(rt::StreamDestroy(second));
  std::cout << "MetaX extensions passed, cross-device wait "
            << (count > 1 ? "passed" : "skipped (one device)") << '\n';
}
