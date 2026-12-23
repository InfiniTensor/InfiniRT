#include <array>
#include <atomic>
#include <cstdint>
#include <list>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>

#include "extension_capabilities.h"
#include "native/cuda/hygon/runtime_.h"

namespace infini::rt::runtime {
using Hygon = Runtime<Device::Type::kHygon>;

namespace {

template <class F>
void ResolveMissing(F& entry, const char* name) {
  if (entry) return;
  void* fn = nullptr;
  if (cudaGetDriverEntryPoint(name, &fn, 0) == cudaSuccess)
    entry = reinterpret_cast<F>(fn);
}

void ResolvePrimary(Hygon::ContextDriver& d) {
  ResolveMissing(d.device, "cuDeviceGet");
  ResolveMissing(d.retain, "cuDevicePrimaryCtxRetain");
  ResolveMissing(d.release, "cuDevicePrimaryCtxRelease");
}

}  // namespace

const Hygon::ContextDriver& Hygon::Driver() {
  static const ContextDriver driver = [] {
    ContextDriver d;
    if (d.current) ResolvePrimary(d);
    return d;
  }();
  return driver;
}

namespace {

// A single copy lives in libinfinirt even when a consumer compiles the
// backend headers with hidden visibility or loads multiple local plugins.
struct GraphReplay : Hygon {
  // A wait can join a capture after replay. Captured event nodes cannot
  // complete earlier work, even if the SDK accepts the record.
  static Error CheckMarker(Stream stream, bool* captured = nullptr) {
    cudaStreamCaptureStatus capture{};
    const auto status = cudaStreamIsCapturing(stream, &capture);
    if (status != kSuccess) return status;
    if (capture == cudaStreamCaptureStatusNone) return kSuccess;
    if (captured) *captured = true;
    return capture == cudaStreamCaptureStatusInvalidated
               ? cudaErrorStreamCaptureInvalidated
               : cudaErrorStreamCaptureUnsupported;
  }

  // DTK 26.04 can report a completed graph while its final D2D copy still
  // contains stale data, even without a preceding wait. Close each batch
  // with a device marker before observing completion. No host wait is added.
  // Only a successful native stream synchronization can make a tail
  // reusable. A concurrent observer uses its own event while this one is
  // checked out. SDK-created streams have no RT lifetime to attach it to.
  struct Tail {
    unsigned long long id = 0;
    Event event = nullptr;
  };
  static Error RecordTail(Stream stream) {
    return RecordTailImpl(stream, nullptr);
  }

  static Error RecordTailImpl(Stream stream, Event* reusable) {
    auto status = CheckMarker(stream);
    if (status != kSuccess) return status;
    Event tail = reusable ? std::exchange(*reusable, nullptr) : nullptr;
    if (!tail) {
      status = cudaEventCreateWithFlags(&tail, cudaEventDisableTiming);
      if (status != kSuccess) return status;
    }
    status = cudaEventRecord(tail, stream);
    if (status == kSuccess && reusable) {
      *reusable = tail;
      return status;
    }
    const auto cleanup = cudaEventDestroy(tail);
    return status == kSuccess ? cleanup : status;
  }

  // On DTK, popping the context can leave the runtime device changed
  // even when the driver stack has an explicit parent. Restore both.
  static Error RecordOwnedTail(const ContextDriver& d, Stream stream,
                               CUcontext owner, int implicit_device,
                               Event* reuse) {
    CUcontext current = nullptr;
    auto result = d.current(&current);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    if (current == owner) return RecordTailImpl(stream, reuse);
    int device = 0;
    const auto saved = cudaGetDevice(&device);
    if (saved != kSuccess) return saved;
    // An empty driver stack on the same device already selects the
    // primary context verified at launch. No stack mutation is needed.
    if (!current && device == implicit_device)
      return RecordTailImpl(stream, reuse);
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
    void* context;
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

  static bool HasPrimary(const ContextDriver& d) {
    return d.device && d.retain && d.release;
  }

  static Error RetryContext(void** context) {
    // A missing optional driver can still support recovery via the SDK.
    // Require the same identity for pushed and implicit primary contexts.
    static const auto driver = [] {
      auto d = Driver();
      if (!d.current) {
        ResolveMissing(d.current, "cuCtxGetCurrent");
        ResolvePrimary(d);
      }
      return d;
    }();
    if (!HasPrimary(driver)) return cudaErrorNotSupported;
    return ResolveContext(driver, context, nullptr);
  }

  static Error MarkOrDefer(Stream stream, int device, std::list<Retry>& spare,
                           void* context) {
    const auto status = RecordTail(stream);
    if (status != kSuccess) {
      // Explicit handles remain usable even without context queries. When
      // available, also isolate their retries across contexts on one card.
      if (!context) (void)RetryContext(&context);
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
    void* context = nullptr;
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
  enum class Scope { kDevice, kDefault, kStream, kEvent };
  enum class StreamOrder { kSkip, kBlocking, kNonBlocking };

  // Resolve flags at the boundary. An SDK stream may reuse the same address
  // with different flags. Only blocking streams participate in legacy order.
  static Error ResolveOrder(Stream stream, Scope scope, StreamOrder* order) {
    unsigned flags = 0;
    const auto status = cudaStreamGetFlags(stream, &flags);
    if (status != kSuccess) return status;
    if (!(flags & cudaStreamNonBlocking))
      *order = StreamOrder::kBlocking;
    else if (scope == Scope::kDefault)
      *order = StreamOrder::kSkip;
    else
      *order = StreamOrder::kNonBlocking;
    return kSuccess;
  }

  // A user record and a retry on the same stream must agree on device,
  // context, PTDS thread and legacy aliasing. Hold the retry lock across
  // submission so a later launch cannot be retired by an earlier record.
  template <class Record>
  static Error CoverRetries(Scope scope, Stream stream, Record record) {
    const bool single = scope == Scope::kStream || scope == Scope::kEvent;
    const auto target = stream == cudaStreamLegacy ? nullptr : stream;
    bool recorded = false;
    int device = 0;
    auto status = cudaGetDevice(&device);
    if (status != kSuccess) return status;
    auto* pending = GraphBatches();
    std::lock_guard<std::mutex> lock(pending->retry_mutex);
    auto& retries = pending->retries;
    void* context = nullptr;
    for (auto it = retries.begin(); it != retries.end();) {
      if (single && it->stream != target) {
        ++it;
        continue;
      }
      const bool exact = single && !IsSpecial(stream);
      if (it->device != device) {
        if (exact) return cudaErrorInvalidDevice;
        ++it;
        continue;
      }
      if (it->context) {
        if (!context) {
          status = RetryContext(&context);
          if (status != kSuccess) return status;
        }
        if (context != it->context) {
          if (exact) return cudaErrorInvalidResourceHandle;
          ++it;
          continue;
        }
      }
      if (it->thread && it->thread != ThreadId()) {
        if (scope == Scope::kDevice) return cudaErrorNotReady;
        ++it;
        continue;
      }
      // A failed query leaves the retry intact for its stream or device sync.
      if (scope == Scope::kDefault && !IsSpecial(it->stream)) {
        StreamOrder order;
        status = ResolveOrder(it->stream, scope, &order);
        if (status != kSuccess) return status;
        if (order == StreamOrder::kSkip) {
          ++it;
          continue;
        }
      }
      if (!single || !recorded) {
        status = record(it->stream);
        if (status != kSuccess) return status;
        recorded = true;
      }
      it = retries.erase(it);
    }
    retry_pending.store(!retries.empty(), std::memory_order_release);
    return scope == Scope::kEvent && !recorded ? record(stream) : kSuccess;
  }

  static Error RetryMarkers(Scope scope, Stream stream = nullptr) {
    if (!retry_pending.load(std::memory_order_acquire)) return kSuccess;
    return CoverRetries(scope, stream, RecordTail);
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
    };
    struct Shard {
      std::mutex mutex;
      std::list<Retry> spare;
      using Batches = std::unordered_map<Stream, Batch>;
      Batches streams;
      Batches::node_type spare_node;
      std::unordered_map<Stream, Tail> owned;
      std::array<std::size_t, kSlots> counts{};
      std::atomic<Mask> devices{0};

      // Publish before returning from launch. Keep the bit set through
      // marker submission, including failures. All writers hold mutex.
      void Publish(Stream stream, Batch batch) {
        // A launch followed by a sync starts a new batch every time. Reuse
        // one detached node per shard, never the old handle or its owner.
        if (spare_node.empty()) {
          streams.emplace(stream, batch);
        } else {
          spare_node.key() = stream;
          spare_node.mapped() = batch;
          streams.insert(std::move(spare_node));
        }
        if (++counts[batch.slot] == 1) {
          const auto mask = devices.load(std::memory_order_relaxed);
          devices.store(mask | (Mask{1} << batch.slot),
                        std::memory_order_release);
          active_slots.fetch_add(1, std::memory_order_release);
        }
      }

      void Complete(Batches::iterator it) {
        spare_node = streams.extract(it);
        const auto& batch = spare_node.mapped();
        if (--counts[batch.slot] == 0) {
          const auto mask = devices.load(std::memory_order_relaxed);
          devices.store(mask & ~(Mask{1} << batch.slot),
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

  static PendingGraphs* GraphBatches() try {
    // Keep the table alive through static destruction. If initialization
    // throws, C++ serializes the next attempt instead of caching a null.
    static auto* pending = [] {
      auto* table = new (std::nothrow) PendingGraphs;
      if (!table) throw std::bad_alloc();
      return table;
    }();
    return pending;
  } catch (const std::bad_alloc&) {
    return nullptr;
  }

  static Error SealDevice(Scope scope) {
    const auto retry = RetryMarkers(scope);
    if (retry != kSuccess) return retry;
    if (!PendingGraphs::active_slots.load(std::memory_order_acquire))
      return kSuccess;
    return SealPendingDevice(scope);
  }

  static Error SealPendingDevice(Scope scope) {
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
        if (batch.context == context) {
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
            StreamOrder order;
            auto status = ResolveOrder(it->first, scope, &order);
            if (status != kSuccess) return status;
            if (order == StreamOrder::kSkip) {
              ++it;
              continue;
            }
            if (order == StreamOrder::kNonBlocking) {
              status = RecordTail(it->first);
            } else if (!marked_default) {
              status = RecordTail(nullptr);
              marked_default = true;
            }
            if (status != kSuccess) return status;
          }
          shard.Complete(it++);
          continue;
        }
        ++it;
      }
    }
    return kSuccess;
  }

  static void TrackStream(Stream stream) {
    auto* pending = GraphBatches();
    if (!pending) return;
    unsigned long long id;
    if (cudaStreamGetId(stream, &id) != kSuccess) return;
    auto& shard = pending->For(stream);
    std::lock_guard<std::mutex> lock(shard.mutex);
    try {
      shard.owned.emplace(stream, Tail{id, nullptr});
    } catch (const std::bad_alloc&) {
      // Registration is optional. Fall back to a fresh marker per batch.
    }
  }

  static Error ReleaseStream(Stream stream) {
    auto* pending = GraphBatches();
    if (!pending) return kSuccess;
    auto& shard = pending->For(stream);
    Event event = nullptr;
    {
      std::lock_guard<std::mutex> lock(shard.mutex);
      auto it = shard.owned.find(stream);
      if (it == shard.owned.end()) return kSuccess;
      event = it->second.event;
      shard.owned.erase(it);
    }
    return event ? cudaEventDestroy(event) : kSuccess;
  }

  static Error SealGraphs(Stream stream, Tail* borrowed = nullptr) {
    if (!stream || stream == cudaStreamLegacy)
      return SealDevice(Scope::kDefault);
    const auto retry = RetryMarkers(Scope::kStream, stream);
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
    const auto& d = Driver();
    const auto result = d.owner(stream, &owner);
    if (result != CUDA_SUCCESS) return static_cast<Error>(result);
    Error status = kSuccess;
    if (owner == it->second.context) {
      Tail* slot = nullptr;
      if (borrowed) {
        auto cached = shard.owned.find(stream);
        // A native owner may destroy a stream and reuse its address.
        if (cached != shard.owned.end() &&
            cudaStreamGetId(stream, &borrowed->id) == kSuccess &&
            cached->second.id == borrowed->id)
          slot = &cached->second;
      }
      status = RecordOwnedTail(d, stream, owner, it->second.implicit_device,
                               slot ? &slot->event : nullptr);
      if (status == kSuccess && slot)
        borrowed->event = std::exchange(slot->event, nullptr);
    }
    if (status == kSuccess) {
      shard.Complete(it);
    }
    return status;
  }

  // A record that started with no pending work must not retire a launch
  // published while the SDK was recording the event. Otherwise serialize
  // the native record and retirement with launches on the same stream.
  template <class Record>
  static Error RecordEvent(Stream stream, Record record) {
    const bool retry = retry_pending.load(std::memory_order_acquire);
    if (!retry && (IsSpecial(stream) || !PendingGraphs::active_slots.load(
                                            std::memory_order_acquire)))
      return record();
    auto* pending = GraphBatches();
    auto& shard = pending->For(stream);
    // Launch can publish a retry while holding its shard. Keep that order.
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.streams.find(stream);
    if (!retry && it == shard.streams.end()) return record();
    bool captured = false;
    const auto check = CheckMarker(stream, &captured);
    if (captured) return record();
    if (check != kSuccess) return check;

    const auto status = retry ? CoverRetries(Scope::kEvent, stream,
                                             [&](Stream) { return record(); })
                              : record();
    if (status == kSuccess && it != shard.streams.end()) {
      shard.Complete(it);
    }
    return status;
  }

  static Error Launch(GraphExec exec, Stream stream) {
    auto* pending = GraphBatches();
    if (!pending) return cudaErrorMemoryAllocation;
    const auto& d = Driver();
    if (IsSpecial(stream) || !d.current || !d.owner || !d.push || !d.pop ||
        !HasPrimary(d))
      return LaunchImmediate(exec, stream);

    auto& shard = pending->For(stream);
    CUcontext owner = nullptr;
    auto resolve_owner = [&] {
      return d.owner(stream, &owner) == CUDA_SUCCESS && owner;
    };
    // Keep the driver call out of the critical section for active shards.
    // The mask is only a hint. Another launch can publish before we lock.
    if (shard.devices.load(std::memory_order_acquire) && !resolve_owner())
      return LaunchImmediate(exec, stream);

    std::unique_lock<std::mutex> lock(shard.mutex);
    auto it = shard.streams.find(stream);
    if (it != shard.streams.end()) {
      // An SDK-owned stream's address can be reused on a different device.
      if (!owner && !resolve_owner()) {
        lock.unlock();
        return LaunchImmediate(exec, stream);
      }
      if (it->second.context == owner) return cudaGraphLaunch(exec, stream);
      shard.Complete(it);
    }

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
    // Overlap driver queries with device work on a fresh batch. A failed
    // lookup after submission must only mark the tail, never launch again.
    if (!owner && !resolve_owner())
      return MarkOrDefer(stream, device, shard.spare, nullptr);
    void* context = nullptr;
    bool implicit = false;
    if (ResolveContext(d, &context, &implicit, device) != kSuccess ||
        context != owner)
      return MarkOrDefer(stream, device, shard.spare, owner);
    try {
      shard.Publish(stream, {owner, device % PendingGraphs::kSlots,
                             implicit ? device : -1});
    } catch (const std::bad_alloc&) {
      return MarkOrDefer(stream, device, shard.spare, owner);
    }
    return result;
  }
};

}  // namespace

Hygon::Error Hygon::DeviceSynchronizeImpl() {
  const auto status = GraphReplay::SealDevice(GraphReplay::Scope::kDevice);
  return status == kSuccess ? cudaDeviceSynchronize() : status;
}

// Managed callers serialize submissions on this explicit stream. Never
// bypass a required tail or retry when a physical release prevents marking.
Error QueryWithoutGraphMarker(Stream stream) {
  if (GraphReplay::retry_pending.load(std::memory_order_acquire)) {
    auto* table = GraphReplay::GraphBatches();
    if (!table || GraphReplay::IsSpecial(stream)) return cudaErrorNotReady;
    std::unique_lock<std::mutex> lock(table->retry_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return cudaErrorNotReady;
    // As in CoverRetries(kStream), distinct explicit handles cannot match.
    // A matching handle with a different or unknown device/context is
    // ambiguous: never use a native query to bypass its required marker.
    for (const auto& retry : table->retries)
      if (retry.stream == stream) return cudaErrorNotReady;
  }
  if (GraphReplay::PendingGraphs::active_slots.load(
          std::memory_order_acquire)) {
    auto* table = GraphReplay::GraphBatches();
    if (!table) return cudaErrorNotReady;
    auto& shard = table->For(stream);
    std::unique_lock<std::mutex> lock(shard.mutex, std::try_to_lock);
    if (!lock.owns_lock() || shard.streams.count(stream))
      return cudaErrorNotReady;
  }
  return cudaStreamQuery(stream);
}

Hygon::Error Hygon::StreamQuery(Stream stream) {
  const auto status = GraphReplay::SealGraphs(stream);
  return status == kSuccess ? cudaStreamQuery(stream) : status;
}

Hygon::Error Hygon::MemcpyImpl(void* dst, const void* src, std::size_t bytes,
                               cudaMemcpyKind kind) {
  if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDefault) {
    const auto status = GraphReplay::SealGraphs(nullptr);
    if (status != kSuccess) return status;
  }
  return cudaMemcpy(dst, src, bytes, kind);
}

Hygon::Error Hygon::StreamCreateImpl(Stream* out) {
  const auto status = cudaStreamCreate(out);
  if (status == kSuccess) GraphReplay::TrackStream(*out);
  return status;
}

Hygon::Error Hygon::StreamCreateWithPriority(Stream* out, int priority) {
  const auto status =
      cudaStreamCreateWithPriority(out, cudaStreamDefault, priority);
  if (status == kSuccess) GraphReplay::TrackStream(*out);
  return status;
}

Hygon::Error Hygon::StreamDestroyImpl(Stream stream) {
  auto status = GraphReplay::SealGraphs(stream);
  if (status == kSuccess) status = GraphReplay::ReleaseStream(stream);
  return status == kSuccess ? cudaStreamDestroy(stream) : status;
}

Hygon::Error Hygon::StreamSynchronizeImpl(Stream stream) {
  GraphReplay::Tail tail;
  auto status = GraphReplay::SealGraphs(stream, &tail);
  if (status != kSuccess) return status;
  status = cudaStreamSynchronize(stream);
  if (!tail.event) return status;
  if (status == kSuccess) {
    auto& shard = GraphReplay::GraphBatches()->For(stream);
    std::lock_guard<std::mutex> lock(shard.mutex);
    auto it = shard.owned.find(stream);
    if (it != shard.owned.end() && it->second.id == tail.id &&
        !it->second.event) {
      it->second.event = tail.event;
      return kSuccess;
    }
  }
  const auto cleanup = cudaEventDestroy(tail.event);
  return status == kSuccess ? cleanup : status;
}

Hygon::Error Hygon::RecordEventImpl(Event event, Stream stream) {
  return GraphReplay::RecordEvent(
      stream, [&] { return cudaEventRecord(event, stream); });
}

Hygon::Error Hygon::EventRecordWithFlags(Event event, Stream stream,
                                         unsigned flags) {
  return GraphReplay::RecordEvent(
      stream, [&] { return cudaEventRecordWithFlags(event, stream, flags); });
}

Hygon::Error Hygon::StreamBeginCaptureImpl(Stream stream,
                                           StreamCaptureMode mode) {
  const auto status = GraphReplay::SealGraphs(stream);
  return status == kSuccess ? cudaStreamBeginCapture(stream, mode) : status;
}

Hygon::Error Hygon::GraphLaunchImpl(GraphExec exec, Stream stream) {
  return GraphReplay::Launch(exec, stream);
}

}  // namespace infini::rt::runtime
