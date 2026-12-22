#ifndef INFINI_RT_HYGON_RUNTIME__H_
#define INFINI_RT_HYGON_RUNTIME__H_

#include <dlfcn.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <list>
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
    const auto status = SealDevice(true);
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
  static const ContextDriver& Driver() {
    static const ContextDriver driver;
    return driver;
  }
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
  static Error ResolveActiveContext(void** current, bool* implicit) {
    if (!SupportsCurrentContext()) return cudaErrorNotSupported;
    const auto& d = Driver();
    CUcontext active = nullptr;
    auto result = d.current(&active);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    if (implicit) *implicit = !active;
    // DTK can use the device primary context without a driver context
    // pushed on this thread. Balance our temporary reference immediately.
    if (!active) {
      if (!d.device || !d.retain || !d.release) return cudaErrorNotSupported;
      int index = 0;
      const auto e = cudaGetDevice(&index);
      if (e != kSuccess) return e;
      CUdevice device;
      result = d.device(&device, index);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
      result = d.retain(&active, device);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
      result = d.release(device);
      if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    }
    *current = active;
    return kSuccess;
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
  static Error EventRecordWithFlags(Event event, Stream stream,
                                    unsigned flags) {
    return Recorded(stream, cudaEventRecordWithFlags(event, stream, flags));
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

  // On DTK, popping the context can leave the runtime device changed
  // even when the driver stack has an explicit parent. Restore both.
  static Error RecordOwnedTail(Stream stream, CUcontext owner,
                               int implicit_device) {
    const auto& d = Driver();
    CUcontext current = nullptr;
    auto result = d.current(&current);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    if (current == owner) return RecordTail(stream);
    int device = 0;
    const auto saved = cudaGetDevice(&device);
    if (saved != kSuccess) return saved;
    // An empty driver stack on the same device already selects the
    // primary context verified at launch. No stack mutation is needed.
    if (!current && device == implicit_device) return RecordTail(stream);
    result = d.push(owner);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    const auto status = RecordTail(stream);
    CUcontext popped = nullptr;
    result = d.pop(&popped);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    const auto restored = cudaSetDevice(device);
    return restored == kSuccess ? status : restored;
  }

  // Reserve recovery storage before launching on special handles or without
  // driver support. A failed immediate marker must never turn the next
  // synchronization into an unprotected success. The caller keeps the stream
  // live and retries in the original context (and thread for PTDS).
  struct Retry {
    Stream stream;
    int device;
    std::size_t thread;
  };
  inline static std::atomic<bool> retry_pending{false};
  static std::size_t ThreadId() {
    static std::atomic<std::size_t> next{1};
    static thread_local const auto id = next.fetch_add(1);
    return id;
  }
  // Reserve before submission. Splicing a failed marker onto the recovery
  // list cannot allocate, even if a batch insertion failed due to host OOM.
  static Error ReserveRetry(std::list<Retry>& spare) {
    if (spare.empty()) {
      try {
        spare.emplace_back();
      } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
      }
    }
    return kSuccess;
  }
  static Error MarkOrDefer(Stream stream, int device, std::list<Retry>& spare) {
    const auto status = RecordTail(stream);
    if (status != kSuccess) {
      spare.front() = {stream == cudaStreamLegacy ? nullptr : stream, device,
                       stream == cudaStreamPerThread ? ThreadId() : 0};
      auto* pending = GraphBatches();
      std::lock_guard<std::mutex> lock(pending->retry_mutex);
      pending->retries.splice(pending->retries.end(), spare);
      retry_pending.store(true, std::memory_order_release);
    }
    return status;
  }
  static Error LaunchImmediate(GraphExec exec, Stream stream) {
    int device = 0;
    auto status = cudaGetDevice(&device);
    if (status != kSuccess) return status;
    std::list<Retry> spare;
    status = ReserveRetry(spare);
    if (status != kSuccess) return status;
    status = cudaGraphLaunch(exec, stream);
    return status == kSuccess ? MarkOrDefer(stream, device, spare) : status;
  }
  static Error RetryMarkers(Stream stream, bool device_sync) {
    if (!retry_pending.load(std::memory_order_acquire)) return kSuccess;
    int device = 0;
    auto status = cudaGetDevice(&device);
    if (status != kSuccess) return status;
    auto* pending = GraphBatches();
    std::lock_guard<std::mutex> lock(pending->retry_mutex);
    auto& retries = pending->retries;
    for (auto it = retries.begin(); it != retries.end();) {
      if (stream && stream != cudaStreamPerThread && it->stream == stream &&
          it->device != device)
        return cudaErrorInvalidDevice;
      if (it->device != device || (stream && it->stream != stream)) {
        ++it;
        continue;
      }
      if (it->thread && it->thread != ThreadId()) {
        if (device_sync) return cudaErrorNotReady;
        ++it;
        continue;
      }
      status = RecordTail(it->stream);
      if (status != kSuccess) return status;
      it = retries.erase(it);
    }
    retry_pending.store(!retries.empty(), std::memory_order_release);
    return kSuccess;
  }

  // Each handle belongs to exactly one shard, including when the caller
  // switches devices. The device masks are hints for bulk completion only.
  // Aliasing device ordinals share a bit but never bypass the context check.
  struct PendingGraphs {
    std::mutex retry_mutex;
    std::list<Retry> retries;
    static constexpr unsigned kSlots = 64;
    using Mask = std::uint64_t;
    // A cleared counter lets the common no-graph case avoid initialization
    // and scanning. Only the first/last pending batch for a device slot in
    // a shard changes the counter. Shard writers are serialized by its lock.
    inline static std::atomic<std::size_t> active_slots{0};
    struct Batch {
      CUcontext context;
      unsigned slot;
      int implicit_device;
      bool pending;
    };
    struct Shard {
      std::mutex mutex;
      std::list<Retry> spare;
      std::unordered_map<Stream, Batch> streams;
      std::array<std::size_t, kSlots> counts{};
      std::atomic<Mask> devices{0};

      // Publish before returning from launch. Keep the bit set through
      // marker submission, including failures. All writers hold mutex.
      void Publish(Batch& batch) {
        if (batch.pending) return;
        batch.pending = true;
        if (++counts[batch.slot] == 1) {
          devices.fetch_or(Mask{1} << batch.slot, std::memory_order_release);
          active_slots.fetch_add(1, std::memory_order_release);
        }
      }

      void Complete(Batch& batch) {
        if (!batch.pending) return;
        batch.pending = false;
        if (--counts[batch.slot] == 0) {
          devices.fetch_and(~(Mask{1} << batch.slot),
                            std::memory_order_release);
          active_slots.fetch_sub(1, std::memory_order_release);
        }
      }
    };
    std::array<Shard, 16> shards;

    Shard& For(Stream stream) {
      return shards[(reinterpret_cast<std::uintptr_t>(stream) >> 6) %
                    shards.size()];
    }
  };

  static PendingGraphs* GraphBatches() {
    // Runtime objects can outlive other static destructors.
    static auto* pending = new (std::nothrow) PendingGraphs;
    return pending;
  }

  static Error SealDevice(bool include_nonblocking) {
    const auto retry = RetryMarkers(nullptr, include_nonblocking);
    if (retry != kSuccess) return retry;
    if (!PendingGraphs::active_slots.load(std::memory_order_acquire))
      return kSuccess;
    return SealPendingDevice(include_nonblocking);
  }

  static Error SealPendingDevice(bool include_nonblocking) {
    auto* pending = GraphBatches();
    if (!pending) return kSuccess;
    void* context = nullptr;
    PendingGraphs::Mask target = 0;
    for (auto& shard : pending->shards) {
      const auto devices = shard.devices.load(std::memory_order_acquire);
      if (!devices) continue;
      if (!target) {
        int device = 0;
        const auto status = cudaGetDevice(&device);
        if (status != kSuccess) return status;
        target = PendingGraphs::Mask{1} << (device % PendingGraphs::kSlots);
      }
      if (!(devices & target)) continue;
      if (!context) {
        const auto status = ActiveContext(&context);
        if (status != kSuccess) return status;
      }
      std::lock_guard<std::mutex> lock(shard.mutex);
      bool marked_default = false;
      for (auto it = shard.streams.begin(); it != shard.streams.end();) {
        auto& batch = it->second;
        if (batch.pending && batch.context == context) {
          // DTK reports INVALID_HANDLE for a stream retired by its SDK
          // owner. Do not enqueue an event on it or on another context
          // reusing its address. Propagate every other driver failure.
          CUcontext owner = nullptr;
          const auto prior = cudaPeekAtLastError();
          const auto result = Driver().owner(it->first, &owner);
          if (result == CUDA_ERROR_INVALID_HANDLE) {
            if (prior == kSuccess &&
                cudaPeekAtLastError() == cudaErrorInvalidResourceHandle)
              (void)cudaGetLastError();
          } else if (result != CUDA_SUCCESS) {
            return static_cast<Error>(result);
          } else if (owner == context) {
            // Resolve flags at the boundary, not on each launch. An SDK
            // stream may reuse the same address with different flags.
            unsigned flags = 0;
            auto status = cudaStreamGetFlags(it->first, &flags);
            if (status != kSuccess) return status;
            if (flags & cudaStreamNonBlocking) {
              if (!include_nonblocking) {
                ++it;
                continue;
              }
              status = RecordTail(it->first);
            } else if (!marked_default) {
              status = RecordTail(nullptr);
              marked_default = true;
            }
            if (status != kSuccess) return status;
          }
          shard.Complete(batch);
          it = shard.streams.erase(it);
          continue;
        }
        ++it;
      }
    }
    return kSuccess;
  }

  static Error SealGraphs(Stream stream) {
    if (!stream || stream == cudaStreamLegacy) return SealDevice(false);
    const auto retry = RetryMarkers(stream, false);
    if (retry != kSuccess) return retry;
    if (!PendingGraphs::active_slots.load(std::memory_order_acquire))
      return kSuccess;
    auto* pending = GraphBatches();
    if (!pending) return kSuccess;
    auto& shard = pending->For(stream);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.streams.find(stream);
    if (it == shard.streams.end()) return kSuccess;
    CUcontext owner = nullptr;
    const auto result = Driver().owner(stream, &owner);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    const auto status =
        owner == it->second.context
            ? RecordOwnedTail(stream, owner, it->second.implicit_device)
            : kSuccess;
    if (status == kSuccess) {
      shard.Complete(it->second);
      shard.streams.erase(it);
    }
    return status;
  }

  static Error Recorded(Stream stream, Error status) {
    if (status == kSuccess && stream &&
        PendingGraphs::active_slots.load(std::memory_order_acquire)) {
      auto& shard = GraphBatches()->For(stream);
      std::lock_guard<std::mutex> lock(shard.mutex);
      auto it = shard.streams.find(stream);
      if (it != shard.streams.end()) {
        shard.Complete(it->second);
        shard.streams.erase(it);
      }
    }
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

  static Error EventRecord(Event event, Stream stream = nullptr) {
    return Recorded(stream, cudaEventRecord(event, stream));
  }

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
    auto* pending = GraphBatches();
    if (!pending) return cudaErrorMemoryAllocation;
    if (!stream || stream == cudaStreamPerThread ||
        stream == cudaStreamLegacy || !SupportsStreamContext() ||
        !Driver().push || !Driver().pop)
      return LaunchImmediate(exec, stream);

    // An SDK-owned stream's address can be reused on a different device.
    CUcontext owner = nullptr;
    if (Driver().owner(stream, &owner) != CUDA_SUCCESS || !owner)
      return LaunchImmediate(exec, stream);
    auto& shard = pending->For(stream);
    std::unique_lock<std::mutex> lock(shard.mutex);
    auto it = shard.streams.find(stream);
    if (it != shard.streams.end() && it->second.context != owner) {
      shard.Complete(it->second);
      shard.streams.erase(it);
      it = shard.streams.end();
    }
    if (it != shard.streams.end()) return cudaGraphLaunch(exec, stream);

    int device = 0;
    auto result = cudaGetDevice(&device);
    if (result != kSuccess) return result;
    result = ReserveRetry(shard.spare);
    if (result != kSuccess) return result;
    // Keep the more expensive primary-context lookup and map insertion
    // off the path to the first launch. The shard stays locked until the
    // work has either been published or marked for immediate completion.
    result = cudaGraphLaunch(exec, stream);
    if (result != kSuccess) return result;
    void* context = nullptr;
    bool implicit = false;
    if (ResolveActiveContext(&context, &implicit) != kSuccess ||
        context != owner)
      return MarkOrDefer(stream, device, shard.spare);
    try {
      auto entry = shard.streams.emplace(
          stream, PendingGraphs::Batch{owner, device % PendingGraphs::kSlots,
                                       implicit ? device : -1, false});
      shard.Publish(entry.first->second);
    } catch (const std::bad_alloc&) {
      return MarkOrDefer(stream, device, shard.spare);
    }
    return result;
  }
};

static_assert(Runtime<Device::Type::kHygon>::Validate());

}  // namespace infini::rt::runtime

#endif
