#ifndef INFINI_RT_ASCEND_RUNTIME__H_
#define INFINI_RT_ASCEND_RUNTIME__H_

#include <dlfcn.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

// clang-format off
#include "acl/acl.h"
// clang-format on

#include "native/ascend/device_.h"
#include "runtime.h"

namespace infini::rt::runtime {

template <>
struct Runtime<Device::Type::kAscend>
    : GraphRuntime<Runtime<Device::Type::kAscend>> {
  using Error = aclError;

  using Stream = aclrtStream;

  using Graph = void*;

  using GraphExec = void*;

  using GraphTaskGroup = void*;

  using Event = void*;

  using StreamCaptureMode = int;

 private:
  // ACL 1.17 (CANN 9.1) declares all of these. Older headers may omit the
  // declarations even when the loaded C ABI exposes the 32-bit enum slots.
#if ACL_MAJOR_VERSION > 1 || (ACL_MAJOR_VERSION == 1 && ACL_MINOR_VERSION >= 17)
  using LastErrorLevel = aclrtLastErrLevel;
  using StreamState = aclrtStreamStatus;
  using CaptureMode = aclmdlRICaptureMode;
  using CaptureStatus = aclmdlRICaptureStatus;
  static constexpr auto kThreadErrors = ACL_RT_THREAD_LEVEL;
  static constexpr auto kComplete = ACL_STREAM_STATUS_COMPLETE;
  static constexpr auto kPending = ACL_STREAM_STATUS_NOT_READY;
  static constexpr auto kDetached = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  static constexpr auto kActive = ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
  static constexpr auto kInvalid = ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED;
#else
  using LastErrorLevel = int;
  using StreamState = int;
  using CaptureMode = int;
  using CaptureStatus = int;
  // Older ACL headers lack these enum declarations. Keep their C ABI values
  // local to the dynamic adapter.
  static constexpr LastErrorLevel kThreadErrors = 0;
  static constexpr StreamState kComplete = 0, kPending = 1;
  static constexpr CaptureStatus kDetached = 0, kActive = 1, kInvalid = 2;
#endif

 public:
  static constexpr Device::Type kDeviceType = Device::Type::kAscend;

  // COMPLETE alone does not guarantee cross-stream visibility. Only
  // synchronization events may be recycled after submitting the wait.
  static constexpr unsigned kDependencyEventSlots = 8;
  static constexpr unsigned kDependencyEventFlags = ACL_EVENT_SYNC;

  // A fresh worker can have no prior device. Never suppress this error
  // when selecting a device or restoring an existing context.
  static constexpr bool IsUnboundDevice(Error status) noexcept {
#ifdef ACL_ERROR_RT_CONTEXT_NULL
    return status == ACL_ERROR_RT_CONTEXT_NULL;
#else
    return status == 107002;  // Older ACL headers omit the macro.
#endif
  }

  // ACL has no context stack. DeviceScope saved the caller's context
  // before selecting this device, so bind the allocation's context last.
  template <class Owner>
  static bool BindCleanupContext(Device device, const Owner& owner) noexcept {
    if (device.type() != kDeviceType || !owner.valid()) return true;
    aclrtContext current = nullptr;
    return owner.device == device && owner.context &&
           aclrtGetCurrentContext(&current) == ACL_SUCCESS &&
           (current == owner.context ||
            aclrtSetCurrentContext(owner.context) == ACL_SUCCESS);
  }

  static constexpr Error kSuccess = ACL_SUCCESS;
  static constexpr Error kErrorMemoryAllocation = ACL_ERROR_RT_DEVICE_OOM;

  static Error SetDevice(int device) {
    const auto status = EnsureInitialized();
    return status == kSuccess ? aclrtSetDevice(device) : status;
  }

  static constexpr auto GetDevice = aclrtGetDevice;

  static bool PciBusId(int device, char* id, int capacity);

  static auto GetDeviceCount(int* count) {
    assert(count != nullptr);
    const auto initialized = EnsureInitialized();
    if (initialized != kSuccess) return initialized;
    std::uint32_t device_count = 0;
    auto status = aclrtGetDeviceCount(&device_count);
    *count = static_cast<int>(device_count);
    return status;
  }

  static constexpr auto DeviceSynchronize = aclrtSynchronizeDevice;

  static bool SupportsLastError() {
    const auto& api = Extensions();
    return api.PeekAtLastError && api.GetLastError;
  }

  static Error PeekAtLastError() {
    const auto peek = Extensions().PeekAtLastError;
    return peek ? peek(kThreadErrors) : Unsupported();
  }

  static Error GetLastError() {
    const auto get = Extensions().GetLastError;
    return get ? get(kThreadErrors) : Unsupported();
  }

  static Error AllocationPendingError() {
    return SupportsLastError() ? PeekAtLastError() : kSuccess;
  }

  static bool AllocationIsOOM(Error error) {
    return error == kErrorMemoryAllocation;
  }

  static Error PrepareAllocationRetry(Error error) {
    return AllocationIsOOM(error) ? ClearAllocationError(error) : error;
  }

  // Qualify the ambiguous allocator status only with same-device capacity data.
  static Error PrepareAllocationRetry(Error error, std::size_t requested) {
    if (AllocationIsOOM(error)) return PrepareAllocationRetry(error);
    if (error != ACL_ERROR_RT_MEMORY_ALLOCATION || requested == 0) return error;
    std::size_t free = 0, total = 0;
    if (MemGetInfo(&free, &total) != kSuccess) return error;
    if (free >= requested || requested > total) return error;
    return ClearAllocationError(error);
  }

  static constexpr auto Malloc = [](void** ptr, std::size_t size) {
    return aclrtMalloc(ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  };

#if ACL_MAJOR_VERSION > 1 || (ACL_MAJOR_VERSION == 1 && ACL_MINOR_VERSION >= 14)
 private:
  // Slice placement and physical backing request different page kinds.
  static std::size_t Granularity(int device,
                                 decltype(aclrtPhysicalMemProp::memAttr) kind,
                                 bool backing) noexcept {
    static const auto query =
        reinterpret_cast<decltype(&aclrtMemGetAllocationGranularity)>(
            dlsym(RTLD_DEFAULT, "aclrtMemGetAllocationGranularity"));
    if (!query || (backing && AllocationPendingError() != kSuccess)) return 0;
    aclrtPhysicalMemProp prop{};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = kind;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    std::size_t bytes = 0;
    auto status =
        query(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED, &bytes);
    if (status == kSuccess) return bytes;
    if (backing) ClearAllocationError(status);
    return 0;
  }

 public:
#if ACL_MAJOR_VERSION > 1 || (ACL_MAJOR_VERSION == 1 && ACL_MINOR_VERSION >= 17)
  static std::size_t PreferredAllocationGranularity(int device) noexcept {
    return Granularity(device, ACL_HBM_MEM_HUGE, false);
  }
#endif
  static std::size_t LinearAllocationGranularity(int device) noexcept {
    return Granularity(device, ACL_HBM_MEM_HUGE1G, true);
  }

  template <class Allocate>
  static Error MallocLinear(void** ptr, std::size_t size, Allocate fallback) {
    if (AllocationPendingError() != kSuccess) return fallback(ptr, size);
    std::size_t free = 0, total = 0;
    auto status = aclrtGetMemInfo(ACL_HBM_MEM_HUGE1G, &free, &total);
    if (status == kSuccess) {
      // The driver can promote smaller pages, so the currently populated
      // free page list can be smaller than a valid reservation.
      if (total < size) return fallback(ptr, size);
      status = aclrtMalloc(ptr, size, ACL_MEM_MALLOC_HUGE1G_ONLY);
      // Capacity may have changed between the query and allocation. Never
      // retry an allocation that returned ownership or an unrelated error.
      if (status == kSuccess || *ptr ||
          (!AllocationIsOOM(status) &&
           status != ACL_ERROR_RT_MEMORY_ALLOCATION &&
           status != ACL_ERROR_RT_FEATURE_NOT_SUPPORT))
        return status;
    }
    const auto pending = ClearAllocationError(status);
    return pending == kSuccess ? fallback(ptr, size) : pending;
  }
#endif

  static bool SupportsHostAllocation() { return true; }

  static Error MallocHost(void** ptr, std::size_t size) {
    return aclrtMallocHost(ptr, size);
  }

  // The experimental aclrtMemPool* API needs a separate pool lifetime and
  // may return ACL_ERROR_RT_FEATURE_NOT_SUPPORT even with all symbols present.
  static bool SupportsAsyncAllocation(Error* = nullptr) { return false; }

  static Error MallocAsync(void**, std::size_t, Stream) {
    return Unsupported();
  }

  static constexpr auto Free = aclrtFree;

  static Error FreeHost(void* ptr) { return aclrtFreeHost(ptr); }

  static Error FreeAsync(void*, Stream) { return Unsupported(); }

  static Error MemGetInfo(std::size_t* free, std::size_t* total) {
    return aclrtGetMemInfo(ACL_HBM_MEM, free, total);
  }

  static constexpr auto Memcpy = [](void* dst, const void* src,
                                    std::size_t count, aclrtMemcpyKind kind) {
    return aclrtMemcpy(dst, count, src, count, kind);
  };

  static constexpr auto MemcpyAsync = [](void* dst, const void* src,
                                         std::size_t count,
                                         aclrtMemcpyKind kind, Stream stream) {
    return aclrtMemcpyAsync(dst, count, src, count, kind, stream);
  };

  static constexpr auto kMemcpyHostToHost = ACL_MEMCPY_HOST_TO_HOST;

  static constexpr auto kMemcpyHostToDevice = ACL_MEMCPY_HOST_TO_DEVICE;

  static constexpr auto kMemcpyDeviceToHost = ACL_MEMCPY_DEVICE_TO_HOST;

  static constexpr auto kMemcpyDeviceToDevice = ACL_MEMCPY_DEVICE_TO_DEVICE;

  static constexpr auto Memset = [](void* ptr, int value, std::size_t count) {
    return aclrtMemset(ptr, count, value, count);
  };

  static constexpr auto MemsetAsync = [](void* ptr, int value,
                                         std::size_t count, Stream stream) {
    return aclrtMemsetAsync(ptr, count, value, count, stream);
  };

  static constexpr auto StreamCreate = aclrtCreateStream;

  static bool SupportsPriorityRange() {
    return Extensions().PriorityRange && Extensions().CreateStreamWithConfig;
  }

  static Error DeviceGetStreamPriorityRange(int* least, int* greatest) {
    if (!least || !greatest) return Unsupported();
    const auto& api = Extensions();
    if (!SupportsPriorityRange()) return Unsupported();
    return api.PriorityRange(least, greatest);
  }

  static bool SupportsPriorityReadback() {
    return Extensions().StreamGetPriority != nullptr;
  }

  static Error StreamGetPriority(Stream stream, int* priority) {
    const auto get = Extensions().StreamGetPriority;
    if (!get || !priority) return Unsupported();
    std::uint32_t actual = 0;
    const auto status = get(stream, &actual);
    if (status == kSuccess) *priority = static_cast<int>(actual);
    return status;
  }

  static Error StreamCreateWithPriority(Stream* out, int priority) {
    // ACL silently clamps priorities. Validate the range before creation
    // even on CANN releases without aclrtStreamGetPriority.
    const auto create = Extensions().CreateStreamWithConfig;
    if (!create || !out || priority < 0) return Unsupported();
    return create(out, static_cast<std::uint32_t>(priority), 0);
  }

  static bool SupportsStreamId() { return Extensions().StreamGetId != nullptr; }

  static Error StreamGetId(Stream stream, unsigned long long* out) {
    const auto get = Extensions().StreamGetId;
    if (!get || !out) return Unsupported();
    std::int32_t id = 0;
    const auto status = get(stream, &id);
    if (status == kSuccess) *out = static_cast<unsigned long long>(id);
    return status;
  }

  static bool SupportsStreamContext() { return false; }

  static bool SupportsCurrentContext() { return true; }

  // aclrtStreamGetId also succeeds in a different context. It cannot verify
  // stream ownership. Report only the explicitly queried thread context.
  static Error StreamContext(Stream, void** current, void** owner) {
    if (!current || !owner) return Unsupported();
    *owner = nullptr;
    return aclrtGetCurrentContext(current);
  }

  static constexpr auto StreamDestroy = aclrtDestroyStream;

  static constexpr auto StreamSynchronize = aclrtSynchronizeStream;

  // A private completion sentinel; real ACL failures pass through unchanged.
  static constexpr Error kEventNotReady = (std::numeric_limits<Error>::min)();

  static bool SupportsStreamQuery() {
    return Extensions().StreamQuery != nullptr;
  }

  static Error StreamQuery(Stream stream) {
    const auto query = Extensions().StreamQuery;
    if (!query) return Unsupported();
    StreamState state{};
    const auto status = query(stream, &state);
    if (status != kSuccess) return status;
    if (state == kComplete) return kSuccess;
    return state == kPending ? kEventNotReady : Unsupported();
  }

  static Error StreamWaitEvent(Stream stream, Event event, unsigned int flags) {
    if (flags != 0) return Unsupported();
    return aclrtStreamWaitEvent(stream, static_cast<aclrtEvent>(event));
  }

  static Error EventCreate(Event* event) {
    return aclrtCreateEventExWithFlag(reinterpret_cast<aclrtEvent*>(event),
                                      ACL_EVENT_SYNC | ACL_EVENT_TIME_LINE);
  }

  // The portable interface accepts backend-native flags; flag 0 selects the
  // timing-capable default. CUDA flag values must not be forwarded here.
  static Error EventCreateWithFlags(Event* event, unsigned int flags) {
    if (flags == 0) return EventCreate(event);
    return aclrtCreateEventExWithFlag(reinterpret_cast<aclrtEvent*>(event),
                                      flags);
  }

  static Error EventRecord(Event event, Stream stream) {
    return aclrtRecordEvent(static_cast<aclrtEvent>(event), stream);
  }

  static bool SupportsEventRecordFlags() { return false; }

  static Error EventRecordWithFlags(Event event, Stream stream,
                                    unsigned int flags) {
    return flags == 0 ? EventRecord(event, stream) : Unsupported();
  }

  static Error EventQuery(Event event) {
    aclrtEventRecordedStatus completion = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    auto status =
        aclrtQueryEventStatus(static_cast<aclrtEvent>(event), &completion);
    if (status != kSuccess) return status;
    return completion == ACL_EVENT_RECORDED_STATUS_COMPLETE ? kSuccess
                                                            : kEventNotReady;
  }

  static Error EventSynchronize(Event event) {
    return aclrtSynchronizeEvent(static_cast<aclrtEvent>(event));
  }

  static Error EventDestroy(Event event) {
    return aclrtDestroyEvent(static_cast<aclrtEvent>(event));
  }

  static Error EventElapsedTime(float* ms, Event start, Event end) {
    return aclrtEventElapsedTime(ms, static_cast<aclrtEvent>(start),
                                 static_cast<aclrtEvent>(end));
  }

  static constexpr StreamCaptureMode kStreamCaptureModeGlobal = 0;

  static constexpr StreamCaptureMode kStreamCaptureModeThreadLocal = 1;

  static constexpr StreamCaptureMode kStreamCaptureModeRelaxed = 2;

  static bool SupportsCaptureQuery() {
    return Extensions().CaptureGetInfo != nullptr;
  }

  static Error StreamCaptureStatus(Stream stream, CaptureState* state) {
    const auto query = Extensions().CaptureGetInfo;
    if (!state || !query) return Unsupported();
    void* model = nullptr;
    CaptureStatus native{};
    const auto status = query(stream, &native, &model);
    if (status == kSuccess)
      *state =
          capture_detail::DecodeCapture(native, kDetached, kActive, kInvalid);
    return status;
  }

  static Error StreamBeginCapture(Stream stream, StreamCaptureMode mode) {
    const auto& api = Extensions();
    if (!api.Available()) {
      return UnsupportedGraphApi();
    }
    return api.CaptureBegin(stream, static_cast<CaptureMode>(mode));
  }

  static Error StreamEndCapture(Stream stream, Graph* graph) {
    assert(graph != nullptr);
    const auto& api = Extensions();
    if (!api.Available()) {
      return UnsupportedGraphApi();
    }
    // Even an invalidated capture must reach CaptureEnd to release the stream.
    void* model_ri = nullptr;
    const auto status = api.CaptureEnd(stream, &model_ri);
    if (status != ACL_SUCCESS) {
      return status;
    }
    *graph = model_ri;
    return ACL_SUCCESS;
  }

  static Error GraphDestroy(Graph graph) {
    const auto& api = Extensions();
    if (api.Destroy == nullptr || graph == nullptr) {
      return ACL_SUCCESS;
    }
    return api.Destroy(graph);
  }

  static Error GraphInstantiate(GraphExec* graph_exec, Graph graph) {
    assert(graph_exec != nullptr);
    *graph_exec = graph;
    return ACL_SUCCESS;
  }

  static Error GraphExecDestroy(GraphExec) { return ACL_SUCCESS; }

  // aclmdlRIUpdate commits edits to one model. It cannot replace a graph
  // executable from a different capture.
  static bool SupportsGraphExecUpdate() { return false; }

  static Error UpdateGraphExec(GraphExec, Graph) { return Unsupported(); }

  static Error GraphLaunch(GraphExec graph_exec, Stream stream) {
    const auto& api = Extensions();
    if (!api.Available()) {
      return UnsupportedGraphApi();
    }
    return api.ExecuteAsync(graph_exec, stream);
  }

  // Task updates are optional even when whole-graph capture is available.
  static bool SupportsGraphCapture() { return Extensions().Available(); }

  static bool SupportsGraphTaskUpdate() {
    return SupportsGraphCapture() && Extensions().TaskUpdateAvailable();
  }

  static Error GraphTaskGroupBegin(Stream stream) {
    const auto& api = Extensions();
    return SupportsGraphTaskUpdate() ? api.TaskGroupBegin(stream)
                                     : UnsupportedGraphApi();
  }

  static Error GraphTaskGroupEnd(Stream stream, GraphTaskGroup* group) {
    assert(group != nullptr);
    const auto& api = Extensions();
    return SupportsGraphTaskUpdate() ? api.TaskGroupEnd(stream, group)
                                     : UnsupportedGraphApi();
  }

  static Error GraphTaskUpdateBegin(Stream stream, GraphTaskGroup group) {
    const auto& api = Extensions();
    return SupportsGraphTaskUpdate() ? api.TaskUpdateBegin(stream, group)
                                     : UnsupportedGraphApi();
  }

  static Error GraphTaskUpdateEnd(Stream stream) {
    const auto& api = Extensions();
    return SupportsGraphTaskUpdate() ? api.TaskUpdateEnd(stream)
                                     : UnsupportedGraphApi();
  }

 private:
  // The caller has already ruled out a stale error before its allocation.
  // Consume only a matching OOM and preserve unrelated thread-local errors.
  static Error ClearAllocationError(Error error) {
    if (!SupportsLastError()) return kSuccess;
    const auto pending = PeekAtLastError();
    if (pending != error) return pending;
    const auto consumed = GetLastError();
    return consumed == error ? kSuccess : consumed;
  }

  static Error EnsureInitialized() {
    // Cache one live epoch; external owners must not finalize while RT is live.
    // No static destructor finalization or post-finalize reinitialization.
    static const Error status = [] {
      const auto result = aclInit(nullptr);
      return result == ACL_ERROR_REPEAT_INITIALIZE ? kSuccess : result;
    }();
    return status;
  }

  struct OptionalApi {
    Error (*LogicDeviceId)(std::int32_t, std::int32_t*) = nullptr;
    Error (*PeekAtLastError)(LastErrorLevel) = nullptr;
    Error (*GetLastError)(LastErrorLevel) = nullptr;
    Error (*PriorityRange)(std::int32_t*, std::int32_t*) = nullptr;
    Error (*CreateStreamWithConfig)(Stream*, std::uint32_t,
                                    std::uint32_t) = nullptr;
    Error (*StreamGetPriority)(Stream, std::uint32_t*) = nullptr;
    Error (*StreamGetId)(Stream, std::int32_t*) = nullptr;
    Error (*StreamQuery)(Stream, StreamState*) = nullptr;

    using CaptureBeginFn = Error (*)(Stream, CaptureMode);
    using CaptureGetInfoFn = Error (*)(Stream, CaptureStatus*, void**);
    using CaptureEndFn = Error (*)(Stream, void**);
    using RiExecuteAsyncFn = Error (*)(void*, Stream);
    using RiDestroyFn = Error (*)(void*);
    using StreamTaskFn = Error (*)(Stream);
    using TaskGroupEndFn = Error (*)(Stream, GraphTaskGroup*);
    using TaskUpdateBeginFn = Error (*)(Stream, GraphTaskGroup);

    CaptureBeginFn CaptureBegin = nullptr;
    CaptureGetInfoFn CaptureGetInfo = nullptr;
    CaptureEndFn CaptureEnd = nullptr;
    RiExecuteAsyncFn ExecuteAsync = nullptr;
    RiDestroyFn Destroy = nullptr;
    StreamTaskFn TaskGroupBegin = nullptr;
    TaskGroupEndFn TaskGroupEnd = nullptr;
    TaskUpdateBeginFn TaskUpdateBegin = nullptr;
    StreamTaskFn TaskUpdateEnd = nullptr;

    bool Available() const {
      return CaptureBegin != nullptr && CaptureGetInfo != nullptr &&
             CaptureEnd != nullptr && ExecuteAsync != nullptr &&
             Destroy != nullptr;
    }

    bool TaskUpdateAvailable() const {
      return TaskGroupBegin != nullptr && TaskGroupEnd != nullptr &&
             TaskUpdateBegin != nullptr && TaskUpdateEnd != nullptr;
    }
  };

  static const OptionalApi& Extensions() {
    static const OptionalApi api = [] {
      OptionalApi loaded{};
      // Some CANN releases do not expose the aclmdlRI* graph symbols in
      // headers or shared objects. Probe them at runtime so non-RI
      // environments can still build and report graph capture as unsupported.
      auto load_symbols = [](void* lib, OptionalApi* api) {
        auto load = [lib](auto* fn, const char* symbol) {
          if (*fn == nullptr) {
            using Fn = std::remove_reference_t<decltype(*fn)>;
            *fn = reinterpret_cast<Fn>(dlsym(lib, symbol));
          }
        };
        load(&api->LogicDeviceId, "aclrtGetLogicDevIdByUserDevId");
        load(&api->PeekAtLastError, "aclrtPeekAtLastError");
        load(&api->GetLastError, "aclrtGetLastError");
        load(&api->PriorityRange, "aclrtDeviceGetStreamPriorityRange");
        load(&api->CreateStreamWithConfig, "aclrtCreateStreamWithConfig");
        load(&api->StreamGetPriority, "aclrtStreamGetPriority");
        load(&api->StreamGetId, "aclrtStreamGetId");
        load(&api->StreamQuery, "aclrtStreamQuery");
        load(&api->CaptureBegin, "aclmdlRICaptureBegin");
        load(&api->CaptureGetInfo, "aclmdlRICaptureGetInfo");
        load(&api->CaptureEnd, "aclmdlRICaptureEnd");
        load(&api->ExecuteAsync, "aclmdlRIExecuteAsync");
        load(&api->Destroy, "aclmdlRIDestroy");
        load(&api->TaskGroupBegin, "aclmdlRICaptureTaskGrpBegin");
        load(&api->TaskGroupEnd, "aclmdlRICaptureTaskGrpEnd");
        load(&api->TaskUpdateBegin, "aclmdlRICaptureTaskUpdateBegin");
        load(&api->TaskUpdateEnd, "aclmdlRICaptureTaskUpdateEnd");
      };

      load_symbols(RTLD_DEFAULT, &loaded);
      if (loaded.Available() && loaded.TaskUpdateAvailable()) {
        return loaded;
      }

      void* lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_NOLOAD);
      if (lib == nullptr) {
        lib = dlopen("libascendcl.so", RTLD_NOW);
      }
      if (lib == nullptr) {
        return loaded;
      }

      load_symbols(lib, &loaded);
      return loaded;
    }();
    return api;
  }

  static Error UnsupportedGraphApi() { return static_cast<Error>(1); }

  static Error Unsupported() { return static_cast<Error>(1); }
};

static_assert(Runtime<Device::Type::kAscend>::Validate());

}  // namespace infini::rt::runtime

#endif
