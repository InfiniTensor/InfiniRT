#include <dlfcn.h>
#include <infini/rt/extensions.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "device_probe.h"

#if defined(INFINI_RT_TEST_ASCENDC_NEG)
extern "C" void submit_test_neg(void*, void*, void*);
#elif __has_include(<aclnnop/aclnn_neg.h>)
#include <aclnnop/aclnn_neg.h>
#endif

namespace {
namespace rt = infini::rt::runtime;

void Require(bool result, const char* expr, int line, int status = 0) {
  if (!result) {
    std::fprintf(stderr, "line %d: %s failed (status %d)\n", line, expr,
                 status);
    std::exit(1);
  }
}
#define REQUIRE(expr) Require((expr), #expr, __LINE__)
#define OK(expr)                                     \
  do {                                               \
    const auto status_ = (expr);                     \
    Require(status_ == 0, #expr, __LINE__, status_); \
  } while (0)

constexpr auto kMode = rt::StreamCaptureMode::kStreamCaptureModeThreadLocal;

void TestStreams(rt::Stream first, rt::Stream second,
                 const rt::ExtensionCapabilities& caps) {
  REQUIRE(caps.current_context && !caps.stream_context);
  REQUIRE(caps.stream_priority_readback ==
          (dlsym(RTLD_DEFAULT, "aclrtStreamGetPriority") != nullptr));
  std::printf("priority readback %s\n",
              caps.stream_priority_readback ? "available" : "unavailable");
  const auto original = rt::CurrentGraphContext(first);
  REQUIRE(original.valid() &&
          original.scope == rt::GraphContext::Scope::Current);
  aclrtContext other{};
  OK(aclrtCreateContext(&other, 0));
  const auto changed = rt::CurrentGraphContext(first);
  REQUIRE(changed.valid() && !changed.matches(original));
  OK(aclrtSetCurrentContext(original.context));
  OK(aclrtDestroyContext(other));
  OK(aclrtSetCurrentContext(original.context));
  REQUIRE(original.matches(rt::CurrentGraphContext(first)));
  if (caps.stream_id) {
    unsigned long long a, b, again;
    OK(rt::StreamGetId(first, &a));
    OK(rt::StreamGetId(second, &b));
    OK(rt::StreamGetId(first, &again));
    REQUIRE(a == again && a != b);
    std::printf("stream IDs %llu and %llu\n", a, b);
  }
}

void TestCapture(rt::Stream s, rt::Stream t, rt::Event start, rt::Event done,
                 void* device, size_t bytes, bool last_error) {
  rt::CaptureState state{};
  OK(rt::StreamGetCaptureState(s, &state));
  REQUIRE(state == rt::CaptureState::Detached);
  // An unjoined secondary stream makes End fail but releases the capture.
  if (last_error) (void)rt::GetLastError();
  OK(rt::StreamBeginCapture(s, kMode));
  OK(rt::EventRecord(start, s));
  OK(rt::StreamWaitEvent(t, start, 0));
  OK(rt::MemsetAsync(device, 2, bytes, t));
  const auto failed = rt::StreamEndCaptureChecked(s);
  REQUIRE(failed.status != rt::kSuccess && !failed.graph);
  REQUIRE(failed.state == rt::CaptureState::Detached);
  if (last_error) {
    REQUIRE(rt::PeekAtLastError() == failed.status);
    using Native = rt::Runtime<infini::rt::Device::Type::kAscend>;
    REQUIRE(Native::AllocationPendingError() == failed.status);
    REQUIRE(Native::PrepareAllocationRetry(ACL_ERROR_RT_DEVICE_OOM) ==
            failed.status);
    REQUIRE(rt::PeekAtLastError() == failed.status);
    REQUIRE(rt::GetLastError() == failed.status);
    OK(rt::PeekAtLastError());
  }
  std::printf("unjoined capture status=%d, detached\n", failed.status);

  OK(rt::StreamBeginCapture(s, kMode));
  OK(rt::StreamGetCaptureState(s, &state));
  REQUIRE(state == rt::CaptureState::Active);
  OK(rt::EventRecordWithFlags(start, s, 0));
  OK(rt::StreamWaitEvent(t, start, 0));
  OK(rt::MemsetAsync(device, 31, bytes, t));
  OK(rt::EventRecord(done, t));
  OK(rt::StreamWaitEvent(s, done, 0));
  auto end = rt::StreamEndCaptureChecked(s);
  OK(end.status);
  REQUIRE(end.state == rt::CaptureState::Detached && end.graph);
  rt::GraphExec exec{};
  OK(rt::GraphInstantiate(&exec, end.graph));
  REQUIRE(rt::GraphExecUpdate(exec, end.graph) != rt::kSuccess);
  OK(rt::GraphLaunch(exec, s));
  OK(rt::StreamSynchronize(s));
  std::vector<unsigned char> data(bytes);
  OK(rt::Memcpy(data.data(), device, bytes, rt::kMemcpyDeviceToHost));
  REQUIRE(
      std::all_of(data.begin(), data.end(), [](auto x) { return x == 31; }));
  OK(rt::GraphExecDestroy(exec));
  OK(rt::GraphDestroy(end.graph));
  std::puts("cross-stream capture and replay PASS");
}

void TestMemoryAndEvents(rt::Stream s, rt::Stream t, int count,
                         const rt::ExtensionCapabilities& caps) {
  REQUIRE(caps.host_allocation && !caps.async_allocation);
  REQUIRE(!caps.graph_exec_update && !caps.event_record_flags);
  constexpr size_t bytes = 1 << 20;
  void *host{}, *device{};
  OK(rt::MallocHost(&host, bytes));
  OK(rt::Malloc(&device, bytes));
  auto* data = static_cast<unsigned char*>(host);
  std::fill_n(data, bytes, 57);
  OK(rt::MemcpyAsync(device, host, bytes, rt::kMemcpyHostToDevice, s));
  rt::Event start{}, done{};
  OK(rt::EventCreateWithFlags(&start, ACL_EVENT_SYNC | ACL_EVENT_TIME_LINE));
  OK(rt::EventCreateWithFlags(&done, ACL_EVENT_SYNC));
  REQUIRE(rt::EventRecordWithFlags(start, s, 1) != rt::kSuccess);
  OK(rt::EventRecordWithFlags(start, s, 0));
  REQUIRE(rt::StreamWaitEvent(t, start, 1) != rt::kSuccess);
  OK(rt::StreamWaitEvent(t, start, 0));
  OK(rt::StreamSynchronize(s));
  std::fill_n(data, bytes, 0);
  // Keep work pending long enough to exercise the busy path. Completion is
  // also legal if the host was descheduled before querying.
  for (int i = 0; i < 64; ++i)
    OK(rt::MemcpyAsync(host, device, bytes, rt::kMemcpyDeviceToHost, t));
  if (caps.stream_query) {
    const auto status = rt::StreamQuery(t);
    REQUIRE(status == rt::kSuccess || rt::IsEventNotReady(status));
    std::printf("query before sync=%d\n", status);
  }
  OK(rt::DeviceSynchronize());
  if (caps.stream_query) OK(rt::StreamQuery(t));
  REQUIRE(std::all_of(data, data + bytes, [](auto x) { return x == 57; }));
  if (count > 1) {
    OK(rt::EventRecord(start, s));
    OK(rt::SetDevice(1));
    rt::Stream peer{};
    OK(rt::StreamCreate(&peer));
    OK(rt::StreamWaitEvent(peer, start, 0));
    OK(rt::StreamSynchronize(peer));
    OK(rt::StreamDestroy(peer));
    OK(rt::SetDevice(0));
    std::puts("cross-device event wait PASS");
  } else {
    std::puts("cross-device event wait skipped (one visible device)");
  }
  using Native = rt::Runtime<infini::rt::Device::Type::kAscend>;
#ifdef INFINI_RT_TEST_REQUIRE_ASCEND_RI
  REQUIRE(Native::SupportsGraphCapture());
#endif
  if (Native::SupportsGraphCapture()) {
    TestCapture(s, t, start, done, device, bytes, caps.last_error);
  } else {
    REQUIRE(!caps.graph_task_update);
    REQUIRE(rt::StreamBeginCapture(s, kMode) != rt::kSuccess);
    REQUIRE(rt::GraphTaskGroupBegin(s) != rt::kSuccess);
    if (!caps.capture_query) {
      rt::CaptureState state{};
      REQUIRE(rt::StreamGetCaptureState(s, &state) != rt::kSuccess);
      REQUIRE(state == rt::CaptureState::Unknown);
    }
    OK(rt::StreamSynchronize(s));
  }
  OK(rt::EventDestroy(start));
  OK(rt::EventDestroy(done));
  OK(rt::Free(device));
  OK(rt::FreeHost(host));
}

// SDMA copies are legal in a captured model but are not updatable tasks on
// 910B2C. Use a real device kernel and change only its input address.
bool TestTaskUpdate(rt::Stream stream) {
#if defined(INFINI_RT_TEST_ASCENDC_NEG) || __has_include(<aclnnop/aclnn_neg.h>)
#ifndef INFINI_RT_TEST_ASCENDC_NEG
  void* ops = dlopen("libopapi.so", RTLD_NOW | RTLD_LOCAL);
  if (!ops) {
    std::fprintf(stderr, "Cannot load libopapi.so (%s)\n", dlerror());
    return false;
  }
  auto tensor = reinterpret_cast<decltype(&aclCreateTensor)>(
      dlsym(ops, "aclCreateTensor"));
  auto destroy = reinterpret_cast<decltype(&aclDestroyTensor)>(
      dlsym(ops, "aclDestroyTensor"));
  auto plan = reinterpret_cast<decltype(&aclnnNegGetWorkspaceSize)>(
      dlsym(ops, "aclnnNegGetWorkspaceSize"));
  auto neg = reinterpret_cast<decltype(&aclnnNeg)>(dlsym(ops, "aclnnNeg"));
  REQUIRE(tensor && destroy && plan && neg);
#endif
  constexpr int64_t n = 4096;
  constexpr size_t bytes = n * sizeof(float);
  void *a{}, *b{}, *out{};
  for (auto ptr : {&a, &b, &out}) OK(rt::Malloc(ptr, bytes));
  std::vector<float> x(n, 2), y(n, 3), result(n);
  OK(rt::Memcpy(a, x.data(), bytes, rt::kMemcpyHostToDevice));
  OK(rt::Memcpy(b, y.data(), bytes, rt::kMemcpyHostToDevice));
#ifdef INFINI_RT_TEST_ASCENDC_NEG
  auto submit = [&](void* input) { submit_test_neg(stream, input, out); };
  void *left = a, *right = b;
  submit(left);
#else
  constexpr int64_t stride = 1;
  auto make = [&](void* p) {
    return tensor(&n, 1, ACL_FLOAT, &stride, 0, ACL_FORMAT_ND, &n, 1, p);
  };
  auto *left = make(a), *right = make(b), *output = make(out);
  REQUIRE(left && right && output);
  void* workspace = nullptr;
  uint64_t capacity = 0;
  auto submit = [&](aclTensor* input, bool warmup = false) {
    aclOpExecutor* executor = nullptr;
    uint64_t size = 0;
    OK(plan(input, output, &size, &executor));
    if (warmup && size) {
      capacity = size;
      OK(rt::Malloc(&workspace, capacity));
    }
    REQUIRE(size <= capacity);
    OK(neg(workspace, size, executor, stream));
  };
  submit(left, true);
#endif
  OK(rt::StreamSynchronize(stream));
  rt::GraphTaskGroup group{};
  OK(rt::StreamBeginCapture(stream, kMode));
  OK(rt::GraphTaskGroupBegin(stream));
  submit(left);
  OK(rt::GraphTaskGroupEnd(stream, &group));
  REQUIRE(group);
  auto end = rt::StreamEndCaptureChecked(stream);
  OK(end.status);
  rt::GraphExec exec{};
  OK(rt::GraphInstantiate(&exec, end.graph));
  auto replay = [&](float expected) {
    OK(rt::MemsetAsync(out, 0, bytes, stream));
    OK(rt::GraphLaunch(exec, stream));
    OK(rt::StreamSynchronize(stream));
    OK(rt::Memcpy(result.data(), out, bytes, rt::kMemcpyDeviceToHost));
    REQUIRE(std::all_of(result.begin(), result.end(),
                        [expected](float f) { return f == expected; }));
    std::printf("Neg replay checked %lld values of %.0f\n",
                static_cast<long long>(n), expected);
  };
  replay(-2);
  OK(rt::GraphTaskUpdateBegin(stream, group));
  submit(right);
  OK(rt::GraphTaskUpdateEnd(stream));
  replay(-3);
  replay(-3);
  OK(rt::GraphExecDestroy(exec));
  OK(rt::GraphDestroy(end.graph));
#ifdef INFINI_RT_TEST_ASCENDC_NEG
  std::puts("AscendC graph task update PASS");
#else
  for (auto t : {left, right, output}) OK(destroy(t));
  if (workspace) OK(rt::Free(workspace));
  std::puts("ACLNN graph task update PASS");
#endif
  for (auto ptr : {a, b, out}) OK(rt::Free(ptr));
  return true;
#else
  (void)stream;
  std::puts("No ACLNN Neg header");
  return false;
#endif
}
}  // namespace

int main(int argc, char** argv) {
  const bool update = argc == 2 && std::strcmp(argv[1], "--task-update") == 0;
  REQUIRE(argc == 1 || update);
  constexpr auto type = infini::rt::Device::Type::kAscend;
  infini::rt::set_runtime_device_type(type);
  int count;
  const int status = infini::rt::test::ProbeDevices(type, count);
#ifdef INFINI_RT_TEST_REQUIRE_ASCEND_RI
  REQUIRE(status == 0);
#endif
  if (status) return status;
  OK(rt::SetDevice(0));
  const auto caps = rt::GetExtensionCapabilities();
  rt::Stream first{}, second{};
  OK(rt::StreamCreate(&first));
  if (update) {
    if (!caps.graph_task_update) std::puts("Graph task update unavailable");
    const bool ran = caps.graph_task_update && TestTaskUpdate(first);
    OK(rt::StreamDestroy(first));
#ifdef INFINI_RT_TEST_REQUIRE_ASCEND_RI
    REQUIRE(ran);
#endif
    return ran ? 0 : 77;
  }
  OK(rt::StreamCreate(&second));
  TestStreams(first, second, caps);
  TestMemoryAndEvents(first, second, count, caps);
  OK(rt::StreamDestroy(second));
  OK(rt::StreamDestroy(first));
  std::puts("Ascend extensions PASS");
}
