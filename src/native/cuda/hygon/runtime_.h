#ifndef INFINI_RT_HYGON_RUNTIME__H_
#define INFINI_RT_HYGON_RUNTIME__H_

#include <atomic>
#include <mutex>
#include <new>
#include <unordered_set>
#include <utility>

// clang-format off
#include <cuda.h>
#include <cuda_runtime.h>
// clang-format on

#include "native/cuda/hygon/device_.h"
#include "native/cuda/runtime_.h"

namespace infini::rt::runtime {

template <>
struct Runtime<Device::Type::kHygon>
    : GraphRuntime<Runtime<Device::Type::kHygon>,
                   CudaRuntime<Runtime<Device::Type::kHygon>>> {
  using Error = cudaError_t;

  using Stream = cudaStream_t;

  using Graph = cudaGraph_t;

  using GraphExec = cudaGraphExec_t;

  using Event = cudaEvent_t;

  using StreamCaptureMode = cudaStreamCaptureMode;

  static constexpr Device::Type kDeviceType = Device::Type::kHygon;

  static constexpr Error kSuccess = cudaSuccess;

  static constexpr Error kEventNotReady = cudaErrorNotReady;

  static constexpr auto SetDevice = cudaSetDevice;

  static constexpr auto GetDevice = [](auto&&... args) {
    return cudaGetDevice(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto GetDeviceCount = [](auto&&... args) {
    return cudaGetDeviceCount(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto DeviceGetAttribute = [](auto&&... args) {
    return cudaDeviceGetAttribute(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto kDevAttrWarpSize = cudaDevAttrWarpSize;

  static constexpr auto kDevAttrComputeCapabilityMajor =
      cudaDevAttrComputeCapabilityMajor;

  static constexpr auto kDevAttrComputeCapabilityMinor =
      cudaDevAttrComputeCapabilityMinor;

  static constexpr auto kDevAttrMaxSharedMemoryPerBlockOptin =
      cudaDevAttrMaxSharedMemoryPerBlockOptin;

  static constexpr auto DeviceSynchronize = [](auto&&... args) {
    return cudaDeviceSynchronize(std::forward<decltype(args)>(args)...);
  };

  static bool SupportsHostAllocation() { return true; }
  static bool SupportsAsyncAllocation() {
    int device = 0, pools = 0;
    return cudaGetDevice(&device) == kSuccess &&
           cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported,
                                  device) == kSuccess &&
           pools;
  }
  static bool SupportsCaptureQuery() { return true; }
  static bool SupportsStreamContext() { return true; }
  static bool SupportsCurrentContext() { return true; }
  static bool SupportsGraphExecUpdate() { return true; }
  static bool SupportsStreamId() { return true; }
  static bool SupportsStreamQuery() { return true; }
  static bool SupportsEventRecordFlags() { return true; }
  static bool SupportsLastError() { return true; }

  static Error DeviceGetStreamPriorityRange(int* least, int* greatest) {
    return cudaDeviceGetStreamPriorityRange(least, greatest);
  }
  static Error StreamCreateWithPriority(Stream* out, int priority) {
    return cudaStreamCreateWithPriority(out, cudaStreamDefault, priority);
  }
  static Error StreamGetPriority(Stream stream, int* priority) {
    return cudaStreamGetPriority(stream, priority);
  }
  static Error StreamQuery(Stream stream) { return cudaStreamQuery(stream); }
  static Error StreamGetId(Stream stream, unsigned long long* id) {
    return cudaStreamGetId(stream, id);
  }
  static Error PeekAtLastError() { return cudaPeekAtLastError(); }
  static Error GetLastError() { return cudaGetLastError(); }
  static Error StreamCaptureStatus(Stream stream, int* state) {
    cudaStreamCaptureStatus status;
    const auto e = cudaStreamIsCapturing(stream, &status);
    if (e == kSuccess) *state = static_cast<int>(status);
    return e;
  }
  static Error StreamContext(Stream stream, void** current, void** owner) {
    CUcontext active = nullptr, source = nullptr;
    auto result = cuStreamGetCtx(stream, &source);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    result = cuCtxGetCurrent(&active);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    // DTK can use the device primary context without a driver context
    // pushed on this thread. Balance our temporary reference immediately.
    if (!active) {
      int index = 0;
      const auto e = cudaGetDevice(&index);
      if (e != kSuccess) return e;
      CUdevice device;
      result = cuDeviceGet(&device, index);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
      result = cuDevicePrimaryCtxRetain(&active, device);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
      result = cuDevicePrimaryCtxRelease(device);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    }
    *current = active;
    *owner = source;
    return kSuccess;
  }
  static Error EventRecordWithFlags(Event event, Stream stream,
                                    unsigned flags) {
    return cudaEventRecordWithFlags(event, stream, flags);
  }
  static Error UpdateGraphExec(GraphExec exec, Graph graph) {
    cudaGraphExecUpdateResultInfo info{};
    const auto status = cudaGraphExecUpdate(exec, graph, &info);
    if (status != kSuccess) return status;
    return info.result == cudaGraphExecUpdateSuccess
               ? kSuccess
               : cudaErrorGraphExecUpdateFailure;
  }

  static Error AllocationPendingError() { return cudaPeekAtLastError(); }

  static bool AllocationIsOOM(Error error) {
    return error == cudaErrorMemoryAllocation;
  }

  static Error PrepareAllocationRetry(Error error) {
    if (!AllocationIsOOM(error)) return error;
    const Error pending = cudaPeekAtLastError();
    if (pending == kSuccess) return kSuccess;
    if (pending != error) return pending;
    const Error consumed = cudaGetLastError();
    return consumed == kSuccess || consumed == error ? kSuccess : consumed;
  }

  static constexpr auto Malloc = [](auto&&... args) {
    return cudaMalloc(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MallocHost = [](auto&&... args) {
    return cudaMallocHost(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MallocAsync = [](auto&&... args) {
    return cudaMallocAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto Free = [](auto&&... args) {
    return cudaFree(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto FreeHost = [](auto&&... args) {
    return cudaFreeHost(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto FreeAsync = [](auto&&... args) {
    return cudaFreeAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MemGetInfo = [](auto&&... args) {
    return cudaMemGetInfo(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto Memcpy = cudaMemcpy;

  static constexpr auto MemcpyAsync = [](auto&&... args) {
    return cudaMemcpyAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto kMemcpyHostToHost = cudaMemcpyHostToHost;

  static constexpr auto kMemcpyHostToDevice = cudaMemcpyHostToDevice;

  static constexpr auto kMemcpyDeviceToHost = cudaMemcpyDeviceToHost;

  static constexpr auto kMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;

  static constexpr auto Memset = cudaMemset;

  static constexpr auto MemsetAsync = [](auto&&... args) {
    return cudaMemsetAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamCreate = [](auto&&... args) {
    return cudaStreamCreate(std::forward<decltype(args)>(args)...);
  };

 private:
  // A stream can be handed to another host thread between wait and launch.
  // Remember its use until destruction, including waits before capture.
  struct WaitedStreams {
    std::atomic<bool> any{false};
    std::mutex mutex;
    std::unordered_set<Stream> streams;
    bool all = false;

    void remember(Stream stream) {
      std::lock_guard<std::mutex> lock(mutex);
      if (!all) {
        try {
          streams.insert(stream);
        } catch (const std::bad_alloc&) {
          // A successful device wait must never lose its ordering guarantee.
          all = true;
        }
      }
      any.store(true);
    }
    bool needed(Stream stream) {
      if (!any.load()) return false;
      std::lock_guard<std::mutex> lock(mutex);
      return all || streams.count(stream);
    }
    void forget(Stream stream) {
      if (!any.load()) return;
      std::lock_guard<std::mutex> lock(mutex);
      streams.erase(stream);
      any.store(all || !streams.empty());
    }
  };

  static WaitedStreams* Waits() {
    // Other static owners may destroy streams during process teardown.
    static auto* waited = new (std::nothrow) WaitedStreams;
    return waited;
  }

 public:
  static constexpr auto StreamDestroy = [](Stream stream) {
    auto* waits = Waits();
    if (waits) waits->forget(stream);
    const auto status = cudaStreamDestroy(stream);
    if (status != kSuccess && waits) waits->remember(stream);
    return status;
  };

  static constexpr auto StreamSynchronize = [](auto&&... args) {
    return cudaStreamSynchronize(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamWaitEvent = [](Stream stream, Event event,
                                             unsigned flags = 0) {
    const auto e = cudaStreamWaitEvent(stream, event, flags);
    if (e == kSuccess) {
      if (auto* waits = Waits()) waits->remember(stream);
    }
    return e;
  };

  static constexpr auto EventCreate = [](auto&&... args) {
    return cudaEventCreate(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventCreateWithFlags = [](auto&&... args) {
    return cudaEventCreateWithFlags(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventRecord = [](auto&&... args) {
    return cudaEventRecord(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventQuery = [](auto&&... args) {
    return cudaEventQuery(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventSynchronize = [](auto&&... args) {
    return cudaEventSynchronize(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventDestroy = [](auto&&... args) {
    return cudaEventDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventElapsedTime = [](auto&&... args) {
    return cudaEventElapsedTime(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto kStreamCaptureModeGlobal = cudaStreamCaptureModeGlobal;

  static constexpr auto kStreamCaptureModeThreadLocal =
      cudaStreamCaptureModeThreadLocal;

  static constexpr auto kStreamCaptureModeRelaxed =
      cudaStreamCaptureModeRelaxed;

  static constexpr auto StreamBeginCapture = [](auto&&... args) {
    return cudaStreamBeginCapture(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamEndCapture = [](auto&&... args) {
    return cudaStreamEndCapture(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto GraphDestroy = [](auto&&... args) {
    return cudaGraphDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto GraphInstantiate = [](GraphExec* graph_exec,
                                              Graph graph) {
    return cudaGraphInstantiate(graph_exec, graph);
  };

  static constexpr auto GraphExecDestroy = [](auto&&... args) {
    return cudaGraphExecDestroy(std::forward<decltype(args)>(args)...);
  };

  // DTK 26.04 can complete StreamSynchronize with stale graph output
  // after an event wait on a blocking stream. Recording a trailing device
  // event closes that dependency without a host wait or a change to the
  // default stream semantics. Graph-only replay stays on the direct path.
  static constexpr auto GraphLaunch = [](GraphExec exec, Stream stream) {
    auto* waits = Waits();
    if (waits && !waits->needed(stream)) return cudaGraphLaunch(exec, stream);
    Event tail = nullptr;
    auto status = cudaEventCreateWithFlags(&tail, cudaEventDisableTiming);
    if (status != kSuccess) return status;
    status = cudaGraphLaunch(exec, stream);
    if (status == kSuccess) status = cudaEventRecord(tail, stream);
    const auto cleanup = cudaEventDestroy(tail);
    return status == kSuccess ? cleanup : status;
  };
};

static_assert(Runtime<Device::Type::kHygon>::Validate());

}  // namespace infini::rt::runtime

#endif
