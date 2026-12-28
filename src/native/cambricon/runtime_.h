#ifndef INFINI_RT_CAMBRICON_RUNTIME__H_
#define INFINI_RT_CAMBRICON_RUNTIME__H_

#include <cnrt.h>
#if defined(__linux__) && __has_include(<cn_api.h>)
#include <cn_api.h>
#include <dlfcn.h>
#endif

#include <cassert>
#include <cstddef>

#include "native/cambricon/device_.h"
#include "runtime.h"

namespace infini::rt::runtime {

template <>
struct Runtime<Device::Type::kCambricon>
    : GraphRuntime<Runtime<Device::Type::kCambricon>> {
  using Error = cnrtRet_t;
  static constexpr Error kErrorMemoryAllocation = cnrtErrorNoMem;

  using Stream = cnrtQueue_t;

  // CNRT exposes graph capture and replay as TaskTopo objects.
  using Graph = cnrtTaskTopo_t;

  using GraphExec = cnrtTaskTopoEntity_t;

  using Event = void*;

  using StreamCaptureMode = cnrtQueueCaptureMode_t;

  static constexpr bool kStreamQueryIsFence = true;
  static constexpr Device::Type kDeviceType = Device::Type::kCambricon;

#ifdef CNRT_RET_SUCCESS
  static constexpr Error kSuccess = CNRT_RET_SUCCESS;
#else
  static constexpr Error kSuccess = cnrtSuccess;
#endif

  static constexpr auto SetDevice = cnrtSetDevice;

  static bool PciBusId(int device, char* id, int capacity) {
    return cnrtDeviceGetPCIBusId(id, capacity, device) == kSuccess;
  }

  static constexpr auto GetDevice = cnrtGetDevice;

  static auto GetDeviceCount(int* count) {
    assert(count != nullptr);
    unsigned int device_count = 0;
    auto status = cnrtGetDeviceCount(&device_count);
    *count = static_cast<int>(device_count);
    return status;
  }

  static constexpr auto DeviceSynchronize = cnrtSyncDevice;

  static bool SupportsLastError() { return true; }

  static Error PeekAtLastError() { return cnrtPeekAtLastError(); }

  static Error GetLastError() { return cnrtGetLastError(); }

  static Error AllocationPendingError() { return PeekAtLastError(); }

  static bool AllocationIsOOM(Error error) {
    return error == kErrorMemoryAllocation;
  }

  static Error PrepareAllocationRetry(Error error) {
    if (!AllocationIsOOM(error)) return error;
    const Error pending = cnrtPeekAtLastError();
    if (pending == kSuccess) return kSuccess;
    if (pending != error) return pending;
    const Error consumed = cnrtGetLastError();
    return consumed == kSuccess || consumed == error ? kSuccess : consumed;
  }

  static constexpr auto Malloc = cnrtMalloc;

  static std::size_t LinearAllocationGranularity(int device) noexcept {
#if defined(__linux__) && __has_include(<cn_api.h>)
    static const auto query = reinterpret_cast<decltype(&cnDeviceGetAttribute)>(
        DriverSymbol("cnDeviceGetAttribute"));
    int bytes = 0;
    if (query &&
        query(&bytes, CN_DEVICE_ATTRIBUTE_LINEAR_RECOMMEND_GRANULARITY,
              device) == CN_SUCCESS &&
        bytes > 0)
      return static_cast<std::size_t>(bytes);
#else
    (void)device;
#endif
    return 0;
  }

  static bool SupportsHostAllocation() { return true; }

  static Error MallocHost(void** ptr, std::size_t bytes) {
    return cnrtHostMalloc(ptr, bytes);
  }

  static bool SupportsAsyncAllocation(Error* status = nullptr) {
    int device = 0;
    cnrtMemPool_t pool = nullptr;
    auto result = GetDevice(&device);
    if (result == kSuccess) result = cnrtDeviceGetMemPool(&pool, device);
    if (status) *status = result;
    return result == kSuccess && pool;
  }

  static Error MallocAsync(void** ptr, std::size_t bytes, Stream stream) {
    return cnrtMemAllocAsync(ptr, bytes, stream);
  }

  static constexpr auto Free = cnrtFree;

  static Error FreeHost(void* ptr) { return cnrtFreeHost(ptr); }

  static Error FreeAsync(void* ptr, Stream stream) {
    return cnrtMemFreeAsync(ptr, stream);
  }

  static Error MemGetInfo(std::size_t* free, std::size_t* total) {
    return cnrtMemGetInfo(free, total);
  }

  static constexpr auto Memcpy = [](void* dst, const void* src,
                                    std::size_t size, auto kind) {
    return cnrtMemcpy(dst, const_cast<void*>(src), size, kind);
  };

  static constexpr auto Memcpy2DAsync = cnrtMemcpy2DAsync;

  static constexpr auto MemcpyAsync = [](void* dst, const void* src,
                                         std::size_t size, auto kind,
                                         Stream stream) {
    return cnrtMemcpyAsync_V2(dst, const_cast<void*>(src), size, stream, kind);
  };

  static constexpr auto kMemcpyHostToHost = cnrtMemcpyHostToHost;

  static constexpr auto kMemcpyHostToDevice = cnrtMemcpyHostToDev;

  static constexpr auto kMemcpyDeviceToHost = cnrtMemcpyDevToHost;

  static constexpr auto kMemcpyDeviceToDevice = cnrtMemcpyDevToDev;

  static constexpr auto Memset = cnrtMemset;

  // InfiniCore emits zero-fill work on the captured queue.
  static constexpr auto MemsetAsync = cnrtMemsetAsync;

  static constexpr auto StreamCreate = cnrtQueueCreate;

  static Error DeviceGetStreamPriorityRange(int* least, int* greatest) {
    if (!least || !greatest) return cnrtErrorArgsInvalid;
    return cnrtDeviceGetQueuePriorityRange(least, greatest);
  }

  static Error StreamCreateWithPriority(Stream* stream, int priority) {
    if (!stream) return cnrtErrorArgsInvalid;
    // Flags are reserved. Priority zero need not be the default priority.
    return cnrtQueueCreateWithPriority(stream, 0, priority);
  }

  static Error StreamGetPriority(Stream stream, int* priority) {
    if (!priority) return cnrtErrorArgsInvalid;
    return cnrtQueueGetPriority(stream, priority);
  }

  static bool SupportsStreamId() { return true; }

  static Error StreamGetId(Stream stream, unsigned long long* id) {
    if (!id) return cnrtErrorArgsInvalid;
    return cnrtQueueGetId(stream, id);
  }

  static bool SupportsCurrentContext() {
#if defined(__linux__) && __has_include(<cn_api.h>)
    return CurrentContextFunction() != nullptr;
#else
    return false;
#endif
  }

  static bool SupportsStreamContext() {
#if defined(__linux__) && __has_include(<cn_api.h>)
    return SupportsCurrentContext() && QueueContextFunction() != nullptr;
#else
    return false;
#endif
  }

  static Error ActiveContext(void** current) {
    if (!current) return cnrtErrorArgsInvalid;
    *current = nullptr;
#if defined(__linux__) && __has_include(<cn_api.h>)
    const auto get = CurrentContextFunction();
    if (!get) return cnrtErrorNotSupport;
    CNcontext context = nullptr;
    const auto status = get(&context);
    if (status != CN_SUCCESS) return static_cast<Error>(status);
    *current = context;
    return kSuccess;
#else
    return cnrtErrorNotSupport;
#endif
  }

  static Error StreamContext(Stream stream, void** current, void** owner) {
    if (!current || !owner) return cnrtErrorArgsInvalid;
    *owner = nullptr;
    const auto status = ActiveContext(current);
    if (status != kSuccess) return status;
#if defined(__linux__) && __has_include(<cn_api.h>)
    const auto get_owner = QueueContextFunction();
    if (!get_owner) return kSuccess;
    CNcontext queue_context = nullptr;
    const auto queue_status = get_owner(stream, &queue_context);
    if (queue_status != CN_SUCCESS) return static_cast<Error>(queue_status);
    *owner = queue_context;
    return kSuccess;
#else
    (void)stream;
    return cnrtErrorNotSupport;
#endif
  }

  static constexpr auto StreamDestroy = cnrtQueueDestroy;

  static constexpr auto StreamSynchronize = cnrtQueueSync;

  static constexpr Error kEventNotReady = cnrtErrorNotReady;

  static bool SupportsStreamQuery() { return true; }

  static Error StreamQuery(Stream stream) {
    const auto status = cnrtQueueQuery(stream);
    return status == cnrtErrorBusy ? kEventNotReady : status;
  }

  static Error StreamWaitEvent(Stream stream, Event event, unsigned int flags) {
    return cnrtQueueWaitNotifier(static_cast<cnrtNotifier_t>(event), stream,
                                 flags);
  }

  static Error EventCreate(Event* event) {
    return cnrtNotifierCreate(reinterpret_cast<cnrtNotifier_t*>(event));
  }

  static Error EventCreateWithFlags(Event* event, unsigned int flags) {
    return cnrtNotifierCreateWithFlags(reinterpret_cast<cnrtNotifier_t*>(event),
                                       flags);
  }

  static Error EventRecord(Event event, Stream stream) {
    return cnrtPlaceNotifier(static_cast<cnrtNotifier_t>(event), stream);
  }

  static bool SupportsEventRecordFlags() { return true; }

  static Error EventRecordWithFlags(Event event, Stream stream,
                                    unsigned int flags) {
    return cnrtPlaceNotifierWithFlags(static_cast<cnrtNotifier_t>(event),
                                      stream, flags);
  }

  static Error EventQuery(Event event) {
    auto status = cnrtQueryNotifier(static_cast<cnrtNotifier_t>(event));
    return status == cnrtErrorBusy ? kEventNotReady : status;
  }

  static Error EventSynchronize(Event event) {
    return cnrtWaitNotifier(static_cast<cnrtNotifier_t>(event));
  }

  static Error EventDestroy(Event event) {
    return cnrtNotifierDestroy(static_cast<cnrtNotifier_t>(event));
  }

  static Error EventElapsedTime(float* ms, Event start, Event end) {
    return cnrtNotifierElapsedTime(static_cast<cnrtNotifier_t>(start),
                                   static_cast<cnrtNotifier_t>(end), ms);
  }

  static constexpr auto kStreamCaptureModeGlobal = cnrtQueueCaptureModeGlobal;

  static constexpr auto kStreamCaptureModeThreadLocal =
      cnrtQueueCaptureModeThreadLocal;

  static constexpr auto kStreamCaptureModeRelaxed = cnrtQueueCaptureModeRelaxed;

  static constexpr auto StreamBeginCapture = cnrtQueueBeginCapture;

  static bool SupportsCaptureQuery() { return true; }

  static Error StreamCaptureStatus(Stream stream, CaptureState* state) {
    if (!state) return cnrtErrorArgsInvalid;
    cnrtQueueCaptureStatus_t status{};
    const auto error = cnrtQueueIsCapturing(stream, &status);
    if (error != kSuccess) return error;
    *state = capture_detail::DecodeCapture(status, cnrtQueueCaptureStatusNone,
                                           cnrtQueueCaptureStatusActive,
                                           cnrtQueueCaptureStatusInvalidated);
    return kSuccess;
  }

  static Error StreamEndCapture(Stream stream, Graph* graph) {
    assert(graph != nullptr);
    return cnrtQueueEndCapture(stream, graph);
  }

  static Error GraphDestroy(Graph graph) {
    return graph == nullptr ? kSuccess : cnrtTaskTopoDestroy(graph);
  }

  static Error GraphInstantiate(GraphExec* graph_exec, Graph graph) {
    assert(graph_exec != nullptr);
    return cnrtTaskTopoInstantiate(graph_exec, graph, nullptr, nullptr, 0);
  }

  static Error GraphExecDestroy(GraphExec graph_exec) {
    return graph_exec == nullptr ? kSuccess
                                 : cnrtTaskTopoEntityDestroy(graph_exec);
  }

  static constexpr auto GraphLaunch = cnrtTaskTopoEntityInvoke;

  static bool SupportsGraphExecUpdate() { return true; }

  static Error UpdateGraphExec(GraphExec exec, Graph graph) {
    if (!exec || !graph) return cnrtErrorArgsInvalid;
    cnrtTaskTopoNode_t node = nullptr;
    cnrtTaskTopoEntityUpdateResult_t result = cnrtTaskTopoEntityUpdateError;
    const auto status = cnrtTaskTopoEntityUpdate(exec, graph, &node, &result);
    if (status != kSuccess) return status;
    return result == cnrtTaskTopoEntityUpdateSuccess
               ? kSuccess
               : cnrtErrorTaskTopoEntityUpdateFailure;
  }

#if defined(__linux__) && __has_include(<cn_api.h>)
 private:
  // CNRT loads CNDrv locally, so RTLD_DEFAULT may not expose these symbols.
  // Resolve lazily to keep mixed-backend binaries loadable without a driver.
  static void* DriverSymbol(const char* name) {
    static void* const module = [] {
      auto* handle = dlopen("libcndrv.so", RTLD_LAZY | RTLD_LOCAL);
      return handle ? handle : dlopen("libcndrv.so.0", RTLD_LAZY | RTLD_LOCAL);
    }();
    return module ? dlsym(module, name) : nullptr;
  }

  static auto CurrentContextFunction() -> decltype(&cnCtxGetCurrent) {
    static const auto function = reinterpret_cast<decltype(&cnCtxGetCurrent)>(
        DriverSymbol("cnCtxGetCurrent"));
    return function;
  }

  static auto QueueContextFunction() -> decltype(&cnQueueGetContext) {
    static const auto function = reinterpret_cast<decltype(&cnQueueGetContext)>(
        DriverSymbol("cnQueueGetContext"));
    return function;
  }
#endif
};

static_assert(Runtime<Device::Type::kCambricon>::Validate());

}  // namespace infini::rt::runtime

#endif
