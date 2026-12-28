#ifndef INFINI_RT_HYGON_RUNTIME__H_
#define INFINI_RT_HYGON_RUNTIME__H_

#include <dlfcn.h>

#include <cstddef>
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

  static constexpr bool kStreamQueryIsFence = true;
  static constexpr Device::Type kDeviceType = Device::Type::kHygon;

  static constexpr Error kSuccess = cudaSuccess;
  static constexpr Error kErrorMemoryAllocation = cudaErrorMemoryAllocation;

  static constexpr Error kEventNotReady = cudaErrorNotReady;

  static constexpr auto SetDevice = cudaSetDevice;

  static bool PciBusId(int device, char* id, int capacity) {
    return cudaDeviceGetPCIBusId(id, capacity, device) == kSuccess;
  }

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

 private:
  static Error DeviceSynchronizeImpl();

 public:
  static constexpr auto DeviceSynchronize = []() {
    return DeviceSynchronizeImpl();
  };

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
  // Keep the optional driver loaded for the lifetime of the cached functions.
  struct ContextDriver {
    void* module = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    template <class F>
    F Resolve(const char* name) const {
      return module ? reinterpret_cast<F>(dlsym(module, name)) : nullptr;
    }
    decltype(&cuCtxGetCurrent) current =
        Resolve<decltype(&cuCtxGetCurrent)>("cuCtxGetCurrent");
    decltype(&cuCtxPushCurrent) push =
        Resolve<decltype(&cuCtxPushCurrent)>("cuCtxPushCurrent_v2");
    decltype(&cuCtxPopCurrent) pop =
        Resolve<decltype(&cuCtxPopCurrent)>("cuCtxPopCurrent_v2");
    decltype(&cuStreamGetCtx) owner =
        Resolve<decltype(&cuStreamGetCtx)>("cuStreamGetCtx");
    decltype(&cuDeviceGet) device =
        Resolve<decltype(&cuDeviceGet)>("cuDeviceGet");
    decltype(&cuDevicePrimaryCtxRetain) retain =
        Resolve<decltype(&cuDevicePrimaryCtxRetain)>(
            "cuDevicePrimaryCtxRetain");
    decltype(&cuDevicePrimaryCtxRelease) release =
        Resolve<decltype(&cuDevicePrimaryCtxRelease)>(
            "cuDevicePrimaryCtxRelease_v2");
  };
  static const ContextDriver& Driver();
  static bool SupportsStreamContext() {
    return SupportsCurrentContext() && Driver().owner;
  }
  static bool SupportsCurrentContext() { return Driver().current != nullptr; }
  static bool SupportsGraphExecUpdate() { return true; }
  static bool SupportsStreamId() { return true; }
  static bool SupportsStreamQuery() { return true; }
  static bool SupportsEventRecordFlags() { return true; }
  static bool SupportsLastError() { return true; }

  static Error DeviceGetStreamPriorityRange(int* least, int* greatest) {
    return cudaDeviceGetStreamPriorityRange(least, greatest);
  }
  static Error StreamCreateWithPriority(Stream* out, int priority);
  static Error StreamGetPriority(Stream stream, int* priority) {
    return cudaStreamGetPriority(stream, priority);
  }
  static Error StreamQuery(Stream stream);
  static Error StreamGetId(Stream stream, unsigned long long* id) {
    return cudaStreamGetId(stream, id);
  }
  static Error PeekAtLastError() { return cudaPeekAtLastError(); }
  static Error GetLastError() { return cudaGetLastError(); }
  static Error StreamCaptureStatus(Stream stream, CaptureState* state) {
    cudaStreamCaptureStatus status;
    const auto e = cudaStreamIsCapturing(stream, &status);
    if (e == kSuccess)
      *state = capture_detail::DecodeCapture(
          status, cudaStreamCaptureStatusNone, cudaStreamCaptureStatusActive,
          cudaStreamCaptureStatusInvalidated);
    return e;
  }

 protected:
  static Error ResolveContext(const ContextDriver& d, void** current,
                              bool* implicit, int index = -1) {
    if (!d.current) return cudaErrorNotSupported;
    CUcontext active = nullptr;
    auto result = d.current(&active);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    if (implicit) *implicit = !active;
    // DTK can use the device primary context without a driver context
    // pushed on this thread. Balance our temporary reference immediately.
    if (!active) {
      if (!d.device || !d.retain || !d.release) return cudaErrorNotSupported;
      if (index < 0) {
        const auto e = cudaGetDevice(&index);
        if (e != kSuccess) return e;
      }
      CUdevice device;
      result = d.device(&device, index);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
      result = d.retain(&active, device);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
      result = d.release(device);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
      if (!active) return cudaErrorNotSupported;
    }
    *current = active;
    return kSuccess;
  }

 public:
  // Keep this proof only for the lifetime of the Arena's service stream.
  // DTK exposes an empty driver stack for the implicit primary context.
  // A pushed context (even on the same device) must take the full path.
  struct OwnedStreamContext {
    void bind(int index, void* owner) noexcept {
      void* current = nullptr;
      bool implicit = false;
      primary =
          owner &&
          ResolveContext(Driver(), &current, &implicit, index) == kSuccess &&
          implicit && current == owner;
    }
    bool matches(int index) const noexcept {
      if (!primary) return false;
      CUcontext current = nullptr;
      int selected = -1;
      return Driver().current(&current) == CUDA_SUCCESS && !current &&
             cudaGetDevice(&selected) == kSuccess && selected == index;
    }

   private:
    bool primary = false;
  };

  static Error ResolveActiveContext(void** current, bool* implicit) {
    return ResolveContext(Driver(), current, implicit);
  }
  static Error ActiveContext(void** current) {
    return ResolveActiveContext(current, nullptr);
  }
  static Error StreamContext(Stream stream, void** current, void** owner) {
    CUcontext source = nullptr;
    if (SupportsStreamContext()) {
      const auto result = Driver().owner(stream, &source);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    }
    const auto status = ActiveContext(current);
    if (status != kSuccess) return status;
    *owner = source;
    return kSuccess;
  }
  static Error EventRecordWithFlags(Event event, Stream stream, unsigned flags);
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
    return error == kErrorMemoryAllocation;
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

 private:
  static Error MemcpyImpl(void* dst, const void* src, std::size_t bytes,
                          cudaMemcpyKind kind);

 public:
  static constexpr auto Memcpy = &MemcpyImpl;

  static constexpr auto Memcpy2DAsync = cudaMemcpy2DAsync;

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

 private:
  static Error StreamCreateImpl(Stream* out);

 public:
  static constexpr auto StreamCreate = [](Stream* out) {
    return StreamCreateImpl(out);
  };

 private:
  static Error StreamDestroyImpl(Stream stream);

 public:
  static constexpr auto StreamDestroy = [](Stream stream) {
    return StreamDestroyImpl(stream);
  };

 private:
  static Error StreamSynchronizeImpl(Stream stream);

 public:
  static constexpr auto StreamSynchronize = [](Stream stream) {
    return StreamSynchronizeImpl(stream);
  };

  static constexpr auto StreamWaitEvent = [](Stream stream, Event event,
                                             unsigned flags = 0) {
    return cudaStreamWaitEvent(stream, event, flags);
  };

  static constexpr auto EventCreate = [](auto&&... args) {
    return cudaEventCreate(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventCreateWithFlags = [](auto&&... args) {
    return cudaEventCreateWithFlags(std::forward<decltype(args)>(args)...);
  };

 private:
  static Error RecordEventImpl(Event event, Stream stream);

 public:
  // Keep the default stream even when a consumer copies the callable.
  // All bookkeeping still happens in the shared library.
  static constexpr auto EventRecord = [](Event event, Stream stream = nullptr) {
    return RecordEventImpl(event, stream);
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

 private:
  static Error StreamBeginCaptureImpl(Stream stream, StreamCaptureMode mode);

 public:
  static constexpr auto StreamBeginCapture = [](Stream stream,
                                                StreamCaptureMode mode) {
    return StreamBeginCaptureImpl(stream, mode);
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

 private:
  static Error GraphLaunchImpl(GraphExec exec, Stream stream);

 public:
  static constexpr auto GraphLaunch = [](GraphExec exec, Stream stream) {
    return GraphLaunchImpl(exec, stream);
  };
};

static_assert(Runtime<Device::Type::kHygon>::Validate());

}  // namespace infini::rt::runtime

#endif
