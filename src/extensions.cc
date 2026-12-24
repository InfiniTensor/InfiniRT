#include <infini/rt.h>

#include <algorithm>

#include "device_scope.h"
#include "extension_capabilities.h"
#ifdef WITH_NVIDIA
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

// CMake selects at most one accelerator alongside the optional CPU backend.
// Stream and Error are the selected accelerator's native types.
#if defined(WITH_METAX) || defined(WITH_CAMBRICON) || defined(WITH_ASCEND) || \
    defined(WITH_HYGON)
#define INFINI_RT_NATIVE_EXTENSIONS
#endif
namespace infini::rt::runtime {
namespace {
using Native = generated_detail::DefaultErrorRuntime;
using Type = Device::Type;
constexpr auto unavailable = static_cast<Error>(1);
[[maybe_unused]] bool selected() {
  return runtime_device_type() == generated_detail::kDefaultDeviceType;
}
#ifdef WITH_NVIDIA
template <class Function>
Function driver_function(const char* name) {
#ifdef _WIN32
  const auto module = GetModuleHandleA("nvcuda.dll");
  return module ? reinterpret_cast<Function>(GetProcAddress(module, name))
                : nullptr;
#else
  static void* const module = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  return module ? reinterpret_cast<Function>(dlsym(module, name)) : nullptr;
#endif
}
auto current_context() {
  static auto fn =
      driver_function<decltype(&cuCtxGetCurrent)>("cuCtxGetCurrent");
  return fn;
}
auto set_context() {
  static auto fn =
      driver_function<decltype(&cuCtxSetCurrent)>("cuCtxSetCurrent");
  return fn;
}
auto push_context() {
  static auto fn =
      driver_function<decltype(&cuCtxPushCurrent)>("cuCtxPushCurrent_v2");
  return fn;
}
auto pop_context() {
  static auto fn =
      driver_function<decltype(&cuCtxPopCurrent)>("cuCtxPopCurrent_v2");
  return fn;
}
auto stream_context() {
  static auto fn = driver_function<decltype(&cuStreamGetCtx)>("cuStreamGetCtx");
  return fn;
}
#endif
}  // namespace

const MemoryCapabilities& MemorySupport(Type type) noexcept {
  if (type == Type::kCpu) {
#ifndef __linux__
    static const MemoryCapabilities host{true, false, false, true};
#else
    static const MemoryCapabilities host{true, false, true, true};
#endif
    return host;
  }
  static const MemoryCapabilities unknown;
  if (type != generated_detail::kDefaultDeviceType) return unknown;
  // A build has at most one accelerator. Probe symbol availability once,
  // without selecting a device or querying per-device SDK attributes.
  static const auto accelerator = [] {
    MemoryCapabilities caps;
    caps.device_identity = Native::kDeviceScopedAllocations;
    caps.memory_info = Native::kMemoryInfoSupported;
    caps.device_synchronize = Native::kDeviceSynchronizeSupported;
    caps.unsupported = static_cast<Error>(Native::kUnsupportedMemoryPolicy);
#ifdef INFINI_RT_NATIVE_EXTENSIONS
    caps.current_context = Native::SupportsCurrentContext();
#elif defined(WITH_NVIDIA)
    caps.current_context = current_context() != nullptr;
#endif
    return caps;
  }();
  return accelerator;
}

ExtensionCapabilities GetExtensionCapabilities() {
  Error status;
  return QueryExtensionCapabilities(&status);
}

ExtensionCapabilities QueryExtensionCapabilities(Error* status) {
  *status = kSuccess;
  ExtensionCapabilities out;
  if (runtime_device_type() == Type::kCpu) {
    out.host_allocation = true;
    return out;
  }
  if (!selected()) {
    *status = unavailable;
    return out;
  }
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  out.host_allocation = Native::SupportsHostAllocation();
  out.async_allocation = Native::SupportsAsyncAllocation(status);
  out.capture_query = Native::SupportsCaptureQuery();
  out.current_context = MemorySupport(runtime_device_type()).current_context;
  out.stream_context = Native::SupportsStreamContext();
  out.stream_id = Native::SupportsStreamId();
  out.stream_query = Native::SupportsStreamQuery();
  out.event_create_flags = true;
  out.event_record_flags = Native::SupportsEventRecordFlags();
  out.event_wait_flags = runtime_device_type() != Type::kAscend;
  out.last_error = Native::SupportsLastError();
  out.graph_exec_update = Native::SupportsGraphExecUpdate();
#ifdef WITH_ASCEND
  out.graph_task_update = Native::SupportsGraphTaskUpdate();
#endif
#elif defined(WITH_NVIDIA)
  out.capture_query = out.stream_query = out.host_allocation = out.last_error =
      true;
  out.event_create_flags = true;
  out.current_context = MemorySupport(runtime_device_type()).current_context;
  out.stream_context = out.current_context && stream_context();
  int pools = 0, index = 0;
  *status = cudaGetDevice(&index);
  if (*status == kSuccess)
    *status =
        cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, index);
  out.async_allocation = *status == kSuccess && pools;
#if CUDART_VERSION >= 12000
  out.stream_id = out.graph_exec_update = true;
#endif
#if CUDART_VERSION >= 11010
  out.event_record_flags = out.event_wait_flags = true;
#endif
#elif defined(WITH_ILUVATAR) || defined(WITH_MARS) || defined(WITH_THEAD) || \
    defined(WITH_MOORE)
  out.host_allocation = out.event_create_flags = true;
  out.async_allocation = runtime_device_type() != Type::kMoore;
#elif defined(WITH_KUNLUN)
  // XRE implements MallocAsync synchronously and ignores event flags.
  out.host_allocation = true;
#endif
#if !defined(INFINI_RT_NATIVE_EXTENSIONS) && !defined(WITH_NVIDIA)
  return out;
#else
#ifdef WITH_ASCEND
  out.stream_priority_readback = Native::SupportsPriorityReadback();
  if (!Native::SupportsPriorityRange()) return out;
#endif
  int lo = 0, hi = 0;
  const auto range = DeviceGetStreamPriorityRange(&lo, &hi);
  if (*status == kSuccess) *status = range;
  out.stream_priority = range == kSuccess && lo != hi;
#ifndef WITH_ASCEND
  out.stream_priority_readback = out.stream_priority;
#endif
  return out;
#endif
}

static GraphContext ResolveContext(Stream stream, [[maybe_unused]] bool bind) {
  GraphContext result;
  int index = 0;
  result.native_status = GetDevice(&index);
  if (result.native_status) return result;
  result.device = Device(runtime_device_type(), index);
  if (result.device.type() == Type::kCpu) {
    result.scope = GraphContext::Scope::Device;
    return result;
  }
  if (!selected() || !stream) return result;
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  if (!Native::SupportsCurrentContext()) return result;
  void *current = nullptr, *owner = nullptr;
  result.native_status = Native::StreamContext(stream, &current, &owner);
  if (bind && !result.native_status && !current) {
    result.native_status = SetDevice(index);
    if (!result.native_status)
      result.native_status = Native::StreamContext(stream, &current, &owner);
  }
  if (result.native_status || !current) return result;
  if (!Native::SupportsStreamContext()) {
    result.scope = GraphContext::Scope::Current;
  } else if (owner == current) {
    result.scope = GraphContext::Scope::Native;
  } else {
    return result;
  }
  result.context = current;
#elif defined(WITH_NVIDIA)
  CUcontext current = nullptr, owner = nullptr;
  if (!current_context() || (!bind && !stream_context())) {
    result.native_status = CUDA_ERROR_NOT_SUPPORTED;
    return result;
  }
  result.native_status = current_context()(&current);
  if (bind && !result.native_status && !current) {
    result.native_status = SetDevice(index);
    if (!result.native_status)
      result.native_status = current_context()(&current);
  }
  // Older drivers may expose only the current context. Borrowed queues
  // can validate thread handoff, but cannot certify stream ownership.
  if (!stream_context()) {
    if (!result.native_status && current) {
      result.context = current;
      result.scope = GraphContext::Scope::Current;
    }
    return result;
  }
  if (!result.native_status)
    result.native_status = stream_context()(stream, &owner);
  if (!result.native_status && current && current == owner) {
    result.context = current;
    result.scope = GraphContext::Scope::Native;
  }
#endif
  return result;
}

std::size_t PreferredAllocationGranularity(
    [[maybe_unused]] Device device) noexcept {
#if defined(WITH_ASCEND) &&   \
    (ACL_MAJOR_VERSION > 1 || \
     (ACL_MAJOR_VERSION == 1 && ACL_MINOR_VERSION >= 17))
  if (device.type() == Type::kAscend) {
    static auto query =
        reinterpret_cast<decltype(&aclrtMemGetAllocationGranularity)>(
            dlsym(RTLD_DEFAULT, "aclrtMemGetAllocationGranularity"));
    if (!query) return 0;
    aclrtPhysicalMemProp prop{};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device.index();
    std::size_t bytes = 0;
    if (query(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED, &bytes) ==
        ACL_SUCCESS)
      return bytes;
  }
#endif
  return 0;
}

GraphContext AllocationContext(Device device) noexcept {
  GraphContext result;
  result.device = device;
  const auto& caps = MemorySupport(device.type());
  if (caps.device_identity) {
    result.scope = GraphContext::Scope::Device;
    return result;
  }
  if (!caps.current_context) return result;
#ifdef WITH_NVIDIA
  CUcontext current = nullptr;
  result.native_status = current_context()(&current);
  result.context = current;
#elif defined(WITH_HYGON) || defined(WITH_CAMBRICON)
  result.native_status = Native::ActiveContext(&result.context);
#elif defined(WITH_ASCEND)
  result.native_status = aclrtGetCurrentContext(&result.context);
#elif defined(WITH_METAX)
  mcCtx_t current = nullptr;
  result.native_status = mcCtxGetCurrent(&current);
  result.context = current;
#endif
  if (result.native_status || !result.context) {
    result.context = nullptr;
    return result;
  }
#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
  result.scope = GraphContext::Scope::Native;
#else
  result.scope = GraphContext::Scope::Current;
#endif
  return result;
}

GraphContext CurrentGraphContext(Stream stream) {
  return ResolveContext(stream, false);
}

GraphContext PoolContext(Stream stream) { return ResolveContext(stream, true); }

Error DeviceGetStreamPriorityRange(int* least, int* greatest) {
  if (!least || !greatest) return unavailable;
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  if (selected()) return Native::DeviceGetStreamPriorityRange(least, greatest);
#elif defined(WITH_NVIDIA)
  if (selected()) return cudaDeviceGetStreamPriorityRange(least, greatest);
#endif
  if (runtime_device_type() != Type::kCpu) return unavailable;
  *least = *greatest = 0;
  return kSuccess;
}
Error StreamGetPriority(Stream stream, int* priority) {
  if (!priority) return unavailable;
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  if (selected()) return Native::StreamGetPriority(stream, priority);
#elif defined(WITH_NVIDIA)
  if (selected()) return cudaStreamGetPriority(stream, priority);
#endif
  return unavailable;
}
Error StreamCreateWithPriority(Stream* out, int priority) {
  if (!out) return unavailable;
  *out = nullptr;
#if defined(INFINI_RT_NATIVE_EXTENSIONS) || defined(WITH_NVIDIA)
  if (selected()) {
    int lo, hi;
    auto e = DeviceGetStreamPriorityRange(&lo, &hi);
    if (e != kSuccess) return e;
    if (priority < (std::min)(lo, hi) || priority > (std::max)(lo, hi))
      return unavailable;
    Stream s = nullptr;
#ifdef INFINI_RT_NATIVE_EXTENSIONS
    e = Native::StreamCreateWithPriority(&s, priority);
#else
    e = cudaStreamCreateWithPriority(&s, cudaStreamDefault, priority);
#endif
    if (e != kSuccess) return e;
#ifdef WITH_ASCEND
    // CANN 8.2 provides the range and creation APIs without the getter.
    // Do not discard a valid stream or invent a readback on that SDK.
    if (!Native::SupportsPriorityReadback()) {
      *out = s;
      return kSuccess;
    }
#endif
    int actual;
    e = StreamGetPriority(s, &actual);
    if (e != kSuccess || actual != priority) {
      const auto cleanup = StreamDestroy(s);
      if (cleanup != kSuccess) return cleanup;
      return e == kSuccess ? unavailable : e;
    }
    *out = s;
    return kSuccess;
  }
#endif
  if (runtime_device_type() != Type::kCpu || priority) return unavailable;
  return StreamCreate(out);
}

Error StreamQuery(Stream s) {
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  if (selected()) return Native::StreamQuery(s);
#elif defined(WITH_NVIDIA)
  if (selected()) return cudaStreamQuery(s);
#endif
  return unavailable;
}
Error StreamGetId(Stream s, unsigned long long* id) {
  if (!id) return unavailable;
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  if (selected()) return Native::StreamGetId(s, id);
#elif defined(WITH_NVIDIA) && CUDART_VERSION >= 12000
  if (selected()) return cudaStreamGetId(s, id);
#endif
  return unavailable;
}
Error PeekAtLastError() {
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  if (selected()) return Native::PeekAtLastError();
#elif defined(WITH_NVIDIA)
  if (selected()) return cudaPeekAtLastError();
#endif
  return unavailable;
}
Error GetLastError() {
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  if (selected()) return Native::GetLastError();
#elif defined(WITH_NVIDIA)
  if (selected()) return cudaGetLastError();
#endif
  return unavailable;
}
Error EventRecordWithFlags(Event event, Stream s, unsigned flags) {
  if (!event) return unavailable;
  if (!flags) return EventRecord(event, s);
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  if (selected())
    return Native::EventRecordWithFlags(static_cast<Native::Event>(event), s,
                                        flags);
#elif defined(WITH_NVIDIA) && CUDART_VERSION >= 11010
  if (selected())
    return cudaEventRecordWithFlags(static_cast<cudaEvent_t>(event), s, flags);
#endif
  return unavailable;
}

Error StreamGetCaptureState(Stream s, CaptureState* state) {
  if (!state) return unavailable;
  *state = CaptureState::Unknown;
  if (!selected()) return unavailable;
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  const auto e = Native::StreamCaptureStatus(s, state);
  if (e != kSuccess) return e;
#elif defined(WITH_NVIDIA)
  cudaStreamCaptureStatus native;
  const auto e = cudaStreamIsCapturing(s, &native);
  if (e != kSuccess) return e;
  *state = capture_detail::DecodeCapture(native, cudaStreamCaptureStatusNone,
                                         cudaStreamCaptureStatusActive,
                                         cudaStreamCaptureStatusInvalidated);
#endif
  return *state == CaptureState::Unknown ? unavailable : kSuccess;
}
#ifdef INFINI_RT_HAS_GRAPH_API
CaptureResult StreamEndCaptureChecked(Stream s) {
  CaptureResult result{unavailable, nullptr, CaptureState::Unknown};
  if (runtime_device_type() == Type::kCpu) return result;
  result.status = StreamEndCapture(s, &result.graph);
  if (result.status == kSuccess)
    result.state = CaptureState::Detached;
  else
    (void)StreamGetCaptureState(s, &result.state);
  return result;
}

Error GraphExecUpdate(GraphExec exec, Graph graph) {
  if (!selected() || !exec || !graph) return unavailable;
#ifdef INFINI_RT_NATIVE_EXTENSIONS
  return Native::UpdateGraphExec(static_cast<Native::GraphExec>(exec),
                                 static_cast<Native::Graph>(graph));
#elif defined(WITH_NVIDIA) && CUDART_VERSION >= 12000
  cudaGraphExecUpdateResultInfo info{};
  const auto status =
      cudaGraphExecUpdate(static_cast<cudaGraphExec_t>(exec),
                          static_cast<cudaGraph_t>(graph), &info);
  if (status != kSuccess) return status;
  return info.result == cudaGraphExecUpdateSuccess
             ? kSuccess
             : cudaErrorGraphExecUpdateFailure;
#else
  return unavailable;
#endif
}
Error GraphTaskGroupBegin(Stream s) {
#ifdef WITH_ASCEND
  if (selected()) return Native::GraphTaskGroupBegin(s);
#endif
  return unavailable;
}
Error GraphTaskGroupEnd(Stream s, GraphTaskGroup* group) {
  if (!group) return unavailable;
  *group = nullptr;
#ifdef WITH_ASCEND
  if (selected()) return Native::GraphTaskGroupEnd(s, group);
#endif
  return unavailable;
}
Error GraphTaskUpdateBegin(Stream s, GraphTaskGroup group) {
#ifdef WITH_ASCEND
  if (selected() && group) return Native::GraphTaskUpdateBegin(s, group);
#endif
  return unavailable;
}
Error GraphTaskUpdateEnd(Stream s) {
#ifdef WITH_ASCEND
  if (selected()) return Native::GraphTaskUpdateEnd(s);
#endif
  return unavailable;
}
#endif
}  // namespace infini::rt::runtime

#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
namespace infini::rt::detail {
PoolCleanupScope::Binding::Binding(const runtime::GraphContext& owner) {
  if (owner.scope != runtime::GraphContext::Scope::Native) return;
  CUcontext current = nullptr;
#ifdef WITH_NVIDIA
  const auto get = runtime::current_context();
  const auto push = runtime::push_context();
  const auto pop = runtime::pop_context();
#else
  const auto& driver = runtime::Runtime<Device::Type::kHygon>::Driver();
  const auto get = driver.current;
  const auto push = driver.push;
  const auto pop = driver.pop;
#endif
  if (!get || get(&current) != CUDA_SUCCESS)
    throw std::runtime_error("cannot inspect pool cleanup context");
  if (current == owner.context) return;
#ifdef WITH_HYGON
  if (cudaGetDevice(&previous_device) != cudaSuccess)
    throw std::runtime_error("cannot inspect pool cleanup device");
  // DTK also exposes a primary context through an empty driver stack.
  void* implicit = nullptr;
  if (!current &&
      runtime::Runtime<Device::Type::kHygon>::ActiveContext(&implicit) ==
          cudaSuccess &&
      implicit == owner.context)
    return;
#endif
  if (!push || !pop ||
      push(static_cast<CUcontext>(owner.context)) != CUDA_SUCCESS)
    throw std::runtime_error("cannot enter pool cleanup context");
  pushed = true;
}

PoolCleanupScope::Binding::~Binding() noexcept {
  if (!pushed) return;
  CUcontext previous = nullptr;
#ifdef WITH_NVIDIA
  const auto pop = runtime::pop_context();
#else
  const auto pop = runtime::Runtime<Device::Type::kHygon>::Driver().pop;
#endif
  if (pop(&previous) != CUDA_SUCCESS)
    std::fputs("InfiniRT pool context restoration failed\n", stderr);
#ifdef WITH_HYGON
  if (cudaSetDevice(previous_device) != cudaSuccess)
    std::fputs("InfiniRT pool device restoration failed\n", stderr);
#endif
}
}  // namespace infini::rt::detail
#endif

#ifdef WITH_ASCEND
namespace infini::rt::detail {
DeviceScope::Context::Context(Device::Type target) noexcept {
  constexpr auto npu = Device::Type::kAscend;
  if (previous != npu && target != npu) return;
  // A fresh thread can have no context yet. Let DeviceGuard initialize
  // the device normally in that case. Otherwise preserve an active ACL
  // context even if CPU dispatch temporarily hides its device ordinal.
  if (aclrtGetCurrentContext(&saved) != ACL_SUCCESS) saved = nullptr;
  if (saved && target == npu && previous != npu) set_runtime_device_type(npu);
}

DeviceScope::Context::~Context() noexcept {
  if (runtime_device_type() != previous) set_runtime_device_type(previous);
  if (!saved) return;
  aclrtContext current = nullptr;
  if (aclrtGetCurrentContext(&current) == ACL_SUCCESS && current == saved)
    return;
  const auto status = aclrtSetCurrentContext(saved);
  if (status != ACL_SUCCESS)
    std::fprintf(stderr, "InfiniRT restore ACL context error=%d\n",
                 static_cast<int>(status));
}
}  // namespace infini::rt::detail
#elif defined(WITH_NVIDIA)
namespace infini::rt::detail {
DeviceScope::Context::Context(Device::Type target) noexcept {
  constexpr auto gpu = Device::Type::kNvidia;
  if (previous != gpu && target != gpu) return;
  // A CPU dispatch selection does not imply there is no CUDA context.
  // Let DeviceGuard compare the actual CUDA device before switching it.
  if (target == gpu && previous != gpu) set_runtime_device_type(gpu);
  if (auto get = runtime::current_context(); get && runtime::set_context()) {
    if (get(&saved) != CUDA_SUCCESS) saved = nullptr;
  }
}

DeviceScope::Context::~Context() noexcept {
  if (runtime_device_type() != previous) set_runtime_device_type(previous);
  if (!saved) return;
  CUcontext current = nullptr;
  if (runtime::current_context()(&current) == CUDA_SUCCESS && current == saved)
    return;
  const auto status = runtime::set_context()(saved);
  if (status != CUDA_SUCCESS)
    std::fprintf(stderr, "InfiniRT restore CUDA context error=%d\n",
                 static_cast<int>(status));
}
}  // namespace infini::rt::detail
#endif
