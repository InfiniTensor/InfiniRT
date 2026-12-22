#ifndef INFINI_RT_HYGON_RUNTIME__H_
#define INFINI_RT_HYGON_RUNTIME__H_

#include <algorithm>
#include <mutex>
#include <new>
#include <unordered_map>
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

  static Error DeviceSynchronize() {
    const auto status = SealGraphs(nullptr);
    return status == kSuccess ? cudaDeviceSynchronize() : status;
  }

  static bool SupportsHostAllocation() { return true; }
  static bool SupportsAsyncAllocation(Error* status = nullptr) {
    int device = 0, pools = 0;
    auto result = cudaGetDevice(&device);
    if (result == kSuccess)
      result = cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported,
                                      device);
    if (status) *status = result;
    return result == kSuccess && pools != 0;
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
  static Error StreamQuery(Stream stream) {
    const auto status = SealGraphs(stream);
    return status == kSuccess ? cudaStreamQuery(stream) : status;
  }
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

  static Error Memcpy(void* dst, const void* src, std::size_t bytes,
                      cudaMemcpyKind kind) {
    if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDefault) {
      const auto status = SealGraphs(nullptr);
      if (status != kSuccess) return status;
    }
    return cudaMemcpy(dst, src, bytes, kind);
  }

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
  // DTK 26.04 can report a completed graph while its final D2D copy still
  // contains stale data, even without a preceding wait. Close each batch
  // with a device marker before observing completion. No host wait is added.
  static Error RecordTail(Stream stream) {
    Event tail = nullptr;
    auto status = cudaEventCreateWithFlags(&tail, cudaEventDisableTiming);
    if (status != kSuccess) return status;
    status = cudaEventRecord(tail, stream);
    const auto cleanup = cudaEventDestroy(tail);
    return status == kSuccess ? cleanup : status;
  }

  struct PendingGraphs {
    std::mutex mutex;
    struct Batch {
      int device;
      bool needs_default_tail;
    };
    std::unordered_map<Stream, Batch> streams;
  };

  static PendingGraphs* Pending() {
    // Runtime objects can outlive other static destructors.
    static auto* pending = new (std::nothrow) PendingGraphs;
    return pending;
  }

  static Error SealGraphs(Stream stream) {
    auto* pending = Pending();
    if (!pending) return kSuccess;
    std::lock_guard<std::mutex> lock(pending->mutex);
    if (pending->streams.empty()) return kSuccess;
    // Legacy default-stream ordering covers the current device's blocking
    // streams only. Leave explicit markers pending for other contexts.
    if (!stream || stream == cudaStreamLegacy) {
      int device = 0;
      auto status = cudaGetDevice(&device);
      if (status != kSuccess) return status;
      const auto needs_tail = [device](const auto& entry) {
        return entry.second.device == device && entry.second.needs_default_tail;
      };
      auto& streams = pending->streams;
      if (std::none_of(streams.begin(), streams.end(), needs_tail))
        return kSuccess;
      status = RecordTail(nullptr);
      // Repeated default-stream queries must not enqueue a fresh marker
      // every time while waiting for the previous one.
      if (status == kSuccess)
        for (auto& entry : streams)
          if (needs_tail(entry)) entry.second.needs_default_tail = false;
      return status;
    }
    auto it = pending->streams.find(stream);
    if (it == pending->streams.end()) return kSuccess;
    const auto status = RecordTail(stream);
    if (status == kSuccess) pending->streams.erase(it);
    return status;
  }

 public:
  static Error StreamDestroy(Stream stream) {
    const auto status = SealGraphs(stream);
    return status == kSuccess ? cudaStreamDestroy(stream) : status;
  }

  static Error StreamSynchronize(Stream stream) {
    const auto status = SealGraphs(stream);
    return status == kSuccess ? cudaStreamSynchronize(stream) : status;
  }

  static Error StreamWaitEvent(Stream stream, Event event, unsigned flags = 0) {
    return cudaStreamWaitEvent(stream, event, flags);
  }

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

  static Error StreamBeginCapture(Stream stream, StreamCaptureMode mode) {
    const auto status = SealGraphs(stream);
    return status == kSuccess ? cudaStreamBeginCapture(stream, mode) : status;
  }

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

  static Error GraphLaunch(GraphExec exec, Stream stream) {
    const auto status = cudaGraphLaunch(exec, stream);
    if (status != kSuccess) return status;
    auto* pending = Pending();
    if (pending && stream && stream != cudaStreamPerThread &&
        stream != cudaStreamLegacy) {
      try {
        std::lock_guard<std::mutex> lock(pending->mutex);
        auto it = pending->streams.find(stream);
        if (it != pending->streams.end()) {
          it->second.needs_default_tail = true;
          return kSuccess;
        }
        // Nonblocking streams do not join the legacy default stream.
        // Give them their own marker, including for device-wide sync.
        unsigned flags = 0;
        int device = 0;
        auto result = cudaStreamGetFlags(stream, &flags);
        if (result == kSuccess) result = cudaGetDevice(&device);
        if (result != kSuccess) {
          (void)RecordTail(stream);
          return result;
        }
        if (flags & cudaStreamNonBlocking) return RecordTail(stream);
        pending->streams.emplace(stream, PendingGraphs::Batch{device, true});
        return kSuccess;
      } catch (const std::bad_alloc&) {
        // Submission has already happened. Preserve ordering on host OOM.
      }
    }
    return RecordTail(stream);
  }
};

static_assert(Runtime<Device::Type::kHygon>::Validate());

}  // namespace infini::rt::runtime

#endif
