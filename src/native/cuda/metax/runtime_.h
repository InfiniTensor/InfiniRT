#ifndef INFINI_RT_METAX_RUNTIME__H_
#define INFINI_RT_METAX_RUNTIME__H_

#include <mcr/mc_runtime.h>

#include <utility>

#include "native/cuda/metax/device_.h"
#include "native/cuda/runtime_.h"

namespace infini::rt::runtime {

template <>
struct Runtime<Device::Type::kMetax>
    : GraphRuntime<Runtime<Device::Type::kMetax>,
                   CudaRuntime<Runtime<Device::Type::kMetax>>> {
  using Error = mcError_t;

  using Stream = mcStream_t;

  using Graph = mcGraph_t;

  using GraphExec = mcGraphExec_t;

  using Event = mcEvent_t;

  using StreamCaptureMode = mcStreamCaptureMode;

  static constexpr bool kStreamQueryIsFence = true;
  static constexpr Device::Type kDeviceType = Device::Type::kMetax;

  static constexpr Error kSuccess = mcSuccess;
  static constexpr Error kErrorMemoryAllocation = mcErrorMemoryAllocation;

  static constexpr Error kEventNotReady = mcErrorNotReady;

  static constexpr auto SetDevice = mcSetDevice;

  static bool PciBusId(int device, char* id, int capacity) {
    return mcDeviceGetPCIBusId(id, capacity, device) == kSuccess;
  }

  static constexpr auto GetDevice = mcGetDevice;

  static constexpr auto GetDeviceCount = mcGetDeviceCount;

  static constexpr auto DeviceSynchronize = mcDeviceSynchronize;

  static constexpr bool SupportsHostAllocation() { return true; }
  // C500 with MACA 3.5.3.18 / KMD 3.6.11 can return overlapping live
  // allocations. Both version APIs expose only 3050 on that installation.
  // Keep allocation and free on the same path for the process lifetime.
  static constexpr bool RequiresSynchronousAllocation(Error status,
                                                      int version) {
    return status != kSuccess || version <= 0 || version == 3050;
  }
  static bool UseSynchronousAllocation() {
    static const bool required = [] {
      int version = 0;
      const auto status = mcRuntimeGetVersion(&version);
      return RequiresSynchronousAllocation(status, version);
    }();
    return required;
  }
  static bool SupportsAsyncAllocation(Error* status = nullptr) {
    if (UseSynchronousAllocation()) {
      if (status) *status = mcSuccess;
      return false;
    }
    int device = 0, supported = 0;
    auto result = mcGetDevice(&device);
    if (result == mcSuccess)
      result = mcDeviceGetAttribute(
          &supported, mcDeviceAttributeMemoryPoolsSupported, device);
    if (status) *status = result;
    return result == mcSuccess && supported != 0;
  }

  static constexpr bool SupportsLastError() { return true; }
  static Error PeekAtLastError() { return mcPeekAtLastError(); }
  static Error GetLastError() { return mcGetLastError(); }

  // MACA also reports a bad context as mcErrorMemoryAllocation. Leave
  // allocation recovery unsupported so idle storage is handed off first.

  static constexpr auto Malloc = [](auto&&... args) {
    return mcMalloc(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MallocHost = [](auto&&... args) {
    return mcMallocHost(std::forward<decltype(args)>(args)...);
  };

  static Error MallocAsync(void** ptr, std::size_t bytes, Stream stream) {
    if (!UseSynchronousAllocation()) return mcMallocAsync(ptr, bytes, stream);
    if (stream) {
      CaptureState state{};
      auto status = StreamCaptureStatus(stream, &state);
      if (status != kSuccess) return status;
      if (state != CaptureState::Detached) return mcErrorInvalidValue;
    }
    return mcMalloc(ptr, bytes);
  }

  static constexpr auto Free = [](auto&&... args) {
    return mcFree(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto FreeHost = [](auto&&... args) {
    return mcFreeHost(std::forward<decltype(args)>(args)...);
  };

  static Error FreeAsync(void* ptr, Stream stream) {
    if (!UseSynchronousAllocation()) return mcFreeAsync(ptr, stream);
    // Direct users may still have work pending on this stream.
    auto status = mcStreamSynchronize(stream);
    return status == kSuccess ? mcFree(ptr) : status;
  }

  static constexpr auto MemGetInfo = [](auto&&... args) {
    return mcMemGetInfo(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto Memcpy = [](auto&&... args) {
    return mcMemcpy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto Memcpy2DAsync = mcMemcpy2DAsync;

  static constexpr auto MemcpyAsync = [](auto&&... args) {
    return mcMemcpyAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto kMemcpyHostToHost = mcMemcpyHostToHost;

  static constexpr auto kMemcpyHostToDevice = mcMemcpyHostToDevice;

  static constexpr auto kMemcpyDeviceToHost = mcMemcpyDeviceToHost;

  static constexpr auto kMemcpyDeviceToDevice = mcMemcpyDeviceToDevice;

  static constexpr auto Memset = mcMemset;

  static constexpr auto MemsetAsync = [](auto&&... args) {
    return mcMemsetAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamCreate = [](auto&&... args) {
    return mcStreamCreate(std::forward<decltype(args)>(args)...);
  };

  static Error DeviceGetStreamPriorityRange(int* least, int* greatest) {
    return mcDeviceGetStreamPriorityRange(least, greatest);
  }

  static Error StreamCreateWithPriority(Stream* stream, int priority) {
    return mcStreamCreateWithPriority(stream, mcStreamDefault, priority);
  }

  static Error StreamGetPriority(Stream stream, int* priority) {
    return mcStreamGetPriority(stream, priority);
  }

  static constexpr bool SupportsStreamQuery() { return true; }
  static Error StreamQuery(Stream stream) { return mcStreamQuery(stream); }

  static constexpr bool SupportsStreamId() { return true; }
  static Error StreamGetId(Stream stream, unsigned long long* id) {
    return mcStreamGetId(stream, id);
  }

  static constexpr bool SupportsCurrentContext() { return true; }
  static constexpr bool SupportsStreamContext() { return true; }
  static Error StreamContext(Stream stream, void** current, void** owner) {
    if (!current || !owner) return mcErrorInvalidValue;
    mcCtx_t active = nullptr, source = nullptr;
    auto status = mcCtxGetCurrent(&active);
    if (status != mcSuccess) return status;
    status = mcStreamGetCtx(stream, &source);
    if (status != mcSuccess) return status;
    *current = active;
    *owner = source;
    return mcSuccess;
  }

  static constexpr auto StreamDestroy = [](auto&&... args) {
    return mcStreamDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamSynchronize = [](auto&&... args) {
    return mcStreamSynchronize(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamWaitEvent = [](auto&&... args) {
    return mcStreamWaitEvent(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventCreate = [](auto&&... args) {
    return mcEventCreate(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventCreateWithFlags = [](auto&&... args) {
    return mcEventCreateWithFlags(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventRecord = [](auto&&... args) {
    return mcEventRecord(std::forward<decltype(args)>(args)...);
  };

  static constexpr bool SupportsEventRecordFlags() { return true; }
  static Error EventRecordWithFlags(Event event, Stream stream,
                                    unsigned flags) {
    return mcEventRecordWithFlags(event, stream, flags);
  }

  static constexpr auto EventQuery = [](auto&&... args) {
    return mcEventQuery(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventSynchronize = [](auto&&... args) {
    return mcEventSynchronize(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventDestroy = [](auto&&... args) {
    return mcEventDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventElapsedTime = [](auto&&... args) {
    return mcEventElapsedTime(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto kStreamCaptureModeGlobal = mcStreamCaptureModeGlobal;

  static constexpr auto kStreamCaptureModeThreadLocal =
      mcStreamCaptureModeThreadLocal;

  static constexpr auto kStreamCaptureModeRelaxed = mcStreamCaptureModeRelaxed;

  static constexpr bool SupportsCaptureQuery() { return true; }
  static Error StreamCaptureStatus(Stream stream, CaptureState* state) {
    if (!state) return mcErrorInvalidValue;
    mcStreamCaptureStatus capture{};
    auto status = mcStreamIsCapturing(stream, &capture);
    if (status != mcSuccess) return status;
    *state = capture_detail::DecodeCapture(capture, mcStreamCaptureStatusNone,
                                           mcStreamCaptureStatusActive,
                                           mcStreamCaptureStatusInvalidated);
    return mcSuccess;
  }

  static constexpr auto StreamBeginCapture = [](auto&&... args) {
    return mcStreamBeginCapture(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamEndCapture = [](auto&&... args) {
    return mcStreamEndCapture(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto GraphDestroy = [](auto&&... args) {
    return mcGraphDestroy(std::forward<decltype(args)>(args)...);
  };

  static Error GraphInstantiate(GraphExec* graph_exec, Graph graph) {
    return mcGraphInstantiate(graph_exec, graph, nullptr, nullptr, 0);
  }

  static constexpr bool SupportsGraphExecUpdate() { return true; }
  static Error UpdateGraphExec(GraphExec exec, Graph graph) {
    mcGraphNode_t error_node = nullptr;
    mcGraphExecUpdateResult result = mcGraphExecUpdateError;
    auto status = mcGraphExecUpdate(exec, graph, &error_node, &result);
    if (status != mcSuccess) return status;
    return result == mcGraphExecUpdateSuccess ? mcSuccess
                                              : mcErrorGraphExecUpdateFailure;
  }

  static constexpr auto GraphExecDestroy = [](auto&&... args) {
    return mcGraphExecDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto GraphLaunch = [](auto&&... args) {
    return mcGraphLaunch(std::forward<decltype(args)>(args)...);
  };
};

static_assert(Runtime<Device::Type::kMetax>::Validate());

}  // namespace infini::rt::runtime

#endif
