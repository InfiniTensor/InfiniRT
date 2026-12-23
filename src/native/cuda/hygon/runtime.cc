#include <array>
#include <atomic>
#include <cstdint>
#include <list>
#include <mutex>
#include <new>
#include <unordered_map>

#include "native/cuda/hygon/runtime_.h"

namespace infini::rt::runtime {
using Hygon = Runtime<Device::Type::kHygon>;

const Hygon::ContextDriver& Hygon::Driver() {
  static const ContextDriver driver;
  return driver;
}

namespace {

// A single copy lives in libinfinirt even when a consumer compiles the
// backend headers with hidden visibility or loads multiple local plugins.
struct GraphReplay : Hygon {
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
    CUcontext context;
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
  // Special stream handles are relative to the current context. DTK allows
  // an event created in one context to be recorded in another, so retaining
  // the original event would not by itself identify the launch context.
  static bool IsSpecial(Stream stream) {
    return !stream || stream == cudaStreamLegacy ||
           stream == cudaStreamPerThread;
  }

  static Error RetryContext(CUcontext* context) {
    auto current = Driver().current;
    if (!current) {
      // A partial or unavailable libcuda need not prevent recovery. DTK
      // also exposes the context query via the runtime. This private
      // fallback does not advertise driver support to callers.
      static const auto query = []() -> decltype(&cuCtxGetCurrent) {
        void* fn = nullptr;
        if (cudaGetDriverEntryPoint("cuCtxGetCurrent", &fn, 0) != kSuccess)
          return nullptr;
        return reinterpret_cast<decltype(&cuCtxGetCurrent)>(fn);
      }();
      current = query;
    }
    if (!current) return cudaErrorNotSupported;
    // A null stack denotes the implicit primary context on the saved device.
    return static_cast<Error>(current(context));
  }

  static Error MarkOrDefer(Stream stream, int device, std::list<Retry>& spare,
                           CUcontext context = nullptr) {
    const auto status = RecordTail(stream);
    if (status != kSuccess) {
      spare.front() = {stream == cudaStreamLegacy ? nullptr : stream, device,
                       stream == cudaStreamPerThread ? ThreadId() : 0, context};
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
    // Explicit handles already identify the stream. For special handles
    // require a recoverable identity before submitting any work.
    CUcontext context = nullptr;
    if (IsSpecial(stream)) {
      status = RetryContext(&context);
      if (status != kSuccess) return status;
    }
    std::list<Retry> spare;
    status = ReserveRetry(spare);
    if (status != kSuccess) return status;
    status = cudaGraphLaunch(exec, stream);
    return status == kSuccess ? MarkOrDefer(stream, device, spare, context)
                              : status;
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
      if (IsSpecial(it->stream)) {
        CUcontext context = nullptr;
        status = RetryContext(&context);
        if (status != kSuccess) return status;
        if (context != it->context) {
          ++it;
          continue;
        }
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

  // A record that started with no pending work must not retire a launch
  // published while the SDK was recording the event. Otherwise serialize
  // the native record and retirement with launches on the same stream.
  template <class Record>
  static Error RecordEvent(Stream stream, Record record) {
    if (!stream || !PendingGraphs::active_slots.load(std::memory_order_acquire))
      return record();
    auto& shard = GraphBatches()->For(stream);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.streams.find(stream);
    if (it == shard.streams.end()) return record();

    // A wait may have joined another stream's capture since the last
    // replay. Captured events describe dependencies, not device markers.
    cudaStreamCaptureStatus capture{};
    const auto queried = cudaStreamIsCapturing(stream, &capture);
    const auto status = record();
    if (status == kSuccess && queried == kSuccess &&
        capture == cudaStreamCaptureStatusNone) {
      shard.Complete(it->second);
      shard.streams.erase(it);
    }
    return status;
  }

  static Error Launch(GraphExec exec, Stream stream) {
    auto* pending = GraphBatches();
    if (!pending) return cudaErrorMemoryAllocation;
    if (IsSpecial(stream) || !SupportsStreamContext() || !Driver().push ||
        !Driver().pop)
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

}  // namespace

Hygon::Error Hygon::DeviceSynchronize() {
  const auto status = GraphReplay::SealDevice(true);
  return status == kSuccess ? cudaDeviceSynchronize() : status;
}

Hygon::Error Hygon::StreamQuery(Stream stream) {
  const auto status = GraphReplay::SealGraphs(stream);
  return status == kSuccess ? cudaStreamQuery(stream) : status;
}

Hygon::Error Hygon::Memcpy(void* dst, const void* src, std::size_t bytes,
                           cudaMemcpyKind kind) {
  if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDefault) {
    const auto status = GraphReplay::SealGraphs(nullptr);
    if (status != kSuccess) return status;
  }
  return cudaMemcpy(dst, src, bytes, kind);
}

Hygon::Error Hygon::StreamDestroy(Stream stream) {
  const auto status = GraphReplay::SealGraphs(stream);
  return status == kSuccess ? cudaStreamDestroy(stream) : status;
}

Hygon::Error Hygon::StreamSynchronize(Stream stream) {
  const auto status = GraphReplay::SealGraphs(stream);
  return status == kSuccess ? cudaStreamSynchronize(stream) : status;
}

Hygon::Error Hygon::EventRecord(Event event, Stream stream) {
  return GraphReplay::RecordEvent(
      stream, [&] { return cudaEventRecord(event, stream); });
}

Hygon::Error Hygon::EventRecordWithFlags(Event event, Stream stream,
                                         unsigned flags) {
  return GraphReplay::RecordEvent(
      stream, [&] { return cudaEventRecordWithFlags(event, stream, flags); });
}

Hygon::Error Hygon::StreamBeginCapture(Stream stream, StreamCaptureMode mode) {
  const auto status = GraphReplay::SealGraphs(stream);
  return status == kSuccess ? cudaStreamBeginCapture(stream, mode) : status;
}

Hygon::Error Hygon::GraphLaunch(GraphExec exec, Stream stream) {
  return GraphReplay::Launch(exec, stream);
}

}  // namespace infini::rt::runtime
