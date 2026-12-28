#include <infini/rt/multistream_memory_pool.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "capture_scope.h"
#include "device_scope.h"
#include "direct_allocation.h"
#include "explicit_stream.h"
#include "extension_capabilities.h"
#include "memory_budget.h"
#include "memory_policy.h"
#include "native_memory.h"
#include "pool_activity.h"
#include "pool_space.h"
#include "private_pool_retirement.h"
#include "reclamation.h"
#include "segment_provider.h"
#include "stream_dependency.h"

namespace infini::rt {
namespace {
using runtime::Stream;

std::size_t SplitBoundary() {
  const auto* value = std::getenv("INFINIRT_ON_DEMAND_SPLIT_BYTES");
  if (!value) return 0;
  const auto end = value + std::string_view(value).size();
  std::size_t bytes = 0;
  const auto parsed = std::from_chars(value, end, bytes);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !bytes)
    throw std::invalid_argument("invalid INFINIRT_ON_DEMAND_SPLIT_BYTES");
  return bytes;
}

void RequireEager(Device device) {
  if (device.type() != Device::Type::kCpu && detail::managed_capture_active())
    throw std::logic_error("eager pool operation during managed capture");
}

runtime::GraphContext CheckedContext(runtime::GraphContext context) {
  detail::Check(static_cast<runtime::Error>(context.native_status),
                "cannot identify pool stream context");
  return context;
}

// The service stream exists even on backends with synchronous allocation.
// Raw clients transfer their stream dependencies here before returning.
class ServiceStream {
 public:
  ServiceStream() {
    detail::Check(runtime::StreamCreate(&stream_), "create pool stream");
  }
  ServiceStream(const ServiceStream&) = delete;
  Stream stream() const noexcept { return stream_; }
  runtime::Error close() {
    if (!stream_) return runtime::kSuccess;
    const auto status = runtime::StreamSynchronize(stream_);
    if (status != runtime::kSuccess) return status;
    // StreamDestroy may consume the handle even on failure.
    const auto destroyed = runtime::StreamDestroy(std::exchange(stream_, {}));
    if (destroyed != runtime::kSuccess) {
      detail::PhysicalPhase::report(destroyed, 0);
      std::fprintf(stderr, "Pool stream destruction error=%lld\n",
                   static_cast<long long>(destroyed));
    }
    return runtime::kSuccess;
  }
  ~ServiceStream() {
    auto status = close();
    if (status != runtime::kSuccess) {
      detail::PhysicalPhase::report(status, 0);
      std::fprintf(stderr, "Pool stream cleanup error=%lld\n",
                   static_cast<long long>(status));
    }
  }

 private:
  Stream stream_{};
};
}  // namespace

struct MultiStreamMemoryPool::State {
  struct Cache;
  State() = default;
  State(Device device, MemoryPoolOptions options);
  std::shared_ptr<Cache> cache;
  // Preallocated transfer node, only present on a stream-owning client.
  std::list<Stream> owned;
};

struct MultiStreamMemoryPool::State::Cache : detail::ReclaimNode,
                                             detail::PoolSpace {
  Cache(Device device, const MemoryPoolOptions& options)
      : device_(device),
        layout(device, options.alignment_bytes.value_or(
                           options.policy == MemoryPoolPolicy::Direct
                               ? 1
                               : detail::PoolLayout::default_alignment)) {
    caps = runtime::GetExtensionCapabilities();
    // On first use some drivers expose a transient primary context before
    // any stream is bound. Use the stream's actual identity for sharing.
    if (caps.current_context || caps.stream_context) {
      if (options.policy == MemoryPoolPolicy::Direct)
        context = CheckedContext(runtime::AllocationContext(device));
      if (!context.valid() ||
          (caps.stream_context &&
           context.scope != runtime::GraphContext::Scope::Native))
        ensure_backing();
    } else {
      context = runtime::AllocationContext(device);
    }
  }

  void ensure_backing() {
    if (backing) return;
    backing.emplace();
    if (caps.stream_context || caps.current_context) {
      auto bound = CheckedContext(caps.stream_context
                                      ? runtime::PoolContext(backing->stream())
                                      : runtime::AllocationContext(device_));
      if (!bound.valid() ||
          (context.valid() && (context.device != bound.device ||
                               context.context != bound.context)))
        throw std::runtime_error(
            "cannot identify pool stream context, status=" +
            std::to_string(bound.native_status));
      context = bound;
    }
  }

  std::size_t retained() const {
    if (arena) return reservation.physical_bytes();
    std::size_t bytes = 0;
    for (const auto& entry : blocks) bytes += entry.second.segment.bytes;
    return bytes;
  }

  bool async_reservation() const noexcept {
    // Native linear segments use the synchronous SDK allocator. Publication
    // already requires readiness. Slice reuse stays stream ordered.
    return caps.async_allocation && !reservation.linear();
  }

  void initialize(const MemoryPoolOptions& options, std::size_t bytes) {
    auto device = device_;
    plan.emplace(device, options, caps.stream_query, bytes, layout);
    if (plan->policy != MemoryPoolPolicy::Direct) ensure_backing();
    if (plan->policy == MemoryPoolPolicy::Direct)
      retirement = std::make_shared<detail::DirectRetirement>();
    if (plan->policy == MemoryPoolPolicy::OnDemand)
      segments.emplace(device_, backing->stream(), caps.async_allocation,
                       caps.last_error);
    if (segments && options.reuse == StreamReuse::Automatic &&
        detail::CanRecoverAllocation(device.type()))
      split_boundary = SplitBoundary();
    general.keep_local = plan->keep_local;
    if (plan->capacity) {
      if (device.type() == runtime::generated_detail::kDefaultDeviceType)
        owned_context.bind(device.index(), context.context);
      // The reservation has a single owner. Do not bury its release
      // inside a nested allocator destructor that cannot signal failure.
      const auto physical = reservation.physical_bytes();
      const auto stream = backing->stream();
      auto status = runtime::AllocatePhysical(
          &arena, physical, async_reservation() ? &stream : nullptr,
          reservation.linear());
      detail::Check(status, "reserve arena");
      auto* base = layout.start(arena);
      if (!options.capacity_bytes && !options.alignment_bytes) {
        const auto hint = runtime::PreferredAllocationGranularity(device);
        if (hint > layout.alignment && !(hint & (hint - 1))) page = hint;
      }
      if (device.type() != Device::Type::kCpu)
        detail::Check(runtime::StreamSynchronize(backing->stream()),
                      "initialize arena");
      auto add = [&](Region& region, std::byte* start, std::size_t bytes) {
        region.init(start, bytes);
        // The CPU's null stream lives as long as the Arena. Keep one
        // reference so returning its last slice need not erase and rebuild
        // the lane on the next request, including variable-size misses.
        if (device.type() == Device::Type::kCpu) retain(region, nullptr);
        publish(blocks.try_emplace(start, start, bytes, region).first->second);
      };
      if (device.type() != Device::Type::kCpu && !plan->small_bytes)
        slots = std::make_unique<Slots>();
      if (plan->small_bytes) add(small, base, plan->small_bytes);
      add(general, base + plan->small_bytes,
          plan->capacity - plan->small_bytes);
    }
  }

  // Current-only backends can check the calling thread, but the caller
  // remains responsible for the ownership of each borrowed stream.
  void validate_context(Stream stream) const {
    if (caps.stream_context) {
      if (!context.matches(CheckedContext(runtime::PoolContext(stream))))
        throw std::invalid_argument("stream outside pool context");
    } else if (caps.current_context) {
      auto current = CheckedContext(runtime::AllocationContext(device_));
      if (!current.valid())
        current = CheckedContext(runtime::PoolContext(stream));
      if (!current.valid() || current.device != context.device ||
          current.context != context.context)
        throw std::invalid_argument("foreign pool context");
    }
  }

  void validate(Stream stream) const {
    validate_context(stream);
    if (!caps.capture_query) return;
    runtime::CaptureState capture;
    detail::Check(runtime::StreamGetCaptureState(stream, &capture),
                  "query pool consumer capture");
    if (capture != runtime::CaptureState::Detached)
      throw std::logic_error("eager pool stream is being captured");
  }

  // A bounded set of exact-size reuse slots. Never cache pointers in TLS:
  // the thread only chooses a stripe. A collision falls back to the index.
  struct alignas(64) Slot {
    // Reuse the slot cache line for admission, without partitioning memory.
    detail::PoolActivity::Stripe activity;
    std::mutex mutex;
    Block* block = nullptr;
  };
  struct Slots {
    static constexpr unsigned capacity = 16;
    Slot entries[capacity];
    unsigned mask = 0;  // index mutex only
    alignas(64) std::atomic<std::size_t> active{0}, peak{0};
    Slot& local() {
      static std::atomic<unsigned> next{0};
      static thread_local unsigned index =
          next.fetch_add(1, std::memory_order_relaxed) % capacity;
      return entries[index];
    }
    void charge(std::size_t size) {
      auto n = active.fetch_add(size, std::memory_order_relaxed) + size;
      auto high = peak.load(std::memory_order_relaxed);
      while (n > high &&
             !peak.compare_exchange_weak(high, n, std::memory_order_relaxed)) {
      }
    }
  };
  std::unique_ptr<Slots> slots;
  std::atomic<bool> parallel{false};
  // Serial workloads can alternate streams without taking any slot locks.
  Block* recent[2]{};
  unsigned recent_count = 0;
  // Serial traffic uses the index mutex alone. Once calls overlap, transfer
  // the high-water mark and publish the transition under that mutex.
  void enable_parallel() {
    collect();
    slots->active.store(usage.active_bytes, std::memory_order_relaxed);
    slots->peak.store(usage.peak_bytes, std::memory_order_relaxed);
    parallel.store(true, std::memory_order_release);
  }

  // Index -> slot -> client on the slow path. A hit only takes slot ->
  // client, and never calls the SDK. Detach all stripes before selection
  // or observation, so large requests can still join every free neighbour.
  void collect() noexcept {
    for (unsigned i = 0; i < recent_count; ++i) {
      auto* b = recent[i];
      b->parked = false;
      // A CPU Arena normally returns a ready range at retirement. Restore
      // that state before any general selection, trim or observation.
      if (plan->capacity && device_.type() == Device::Type::kCpu) drop(*b);
      publish(*b);
    }
    recent_count = 0;
    if (!slots || !slots->mask) return;
    for (unsigned i = 0; slots->mask; ++i) {
      if (!(slots->mask & (1u << i))) continue;
      auto& slot = slots->entries[i];
      std::lock_guard<std::mutex> lock(slot.mutex);
      Block* b = std::exchange(slot.block, nullptr);
      slots->mask &= ~(1u << i);
      b->parked = false;
      if (b->live) {
        usage.requested_bytes += b->requested;
        ++usage.active_allocations;
      } else {
        publish(*b);
      }
    }
  }

  Allocation& find(std::byte* ptr) {
    if (retirement) {
      auto it = retirement->allocations.find(ptr);
      if (it == retirement->allocations.end() || !it->second->live)
        throw std::invalid_argument("allocation is not live in this pool");
      return *it->second;
    }
    auto it = blocks.find(ptr);
    if (it != blocks.end() && it->second.parked) {
      collect();
      it = blocks.find(ptr);  // A freed neighbour may have absorbed it.
    }
    if (it == blocks.end() || !it->second.live)
      throw std::invalid_argument("allocation is not live in this pool");
    return it->second;
  }

  void retire(Allocation& allocation,
              std::unique_lock<std::mutex>& lock) noexcept {
    if (!retirement) {
      auto& block = static_cast<Block&>(allocation);
      if (plan->capacity && device_.type() == Device::Type::kCpu) {
        drop(block);
        block.readers.clear();
      }
      // Preserve last-release-first selection for equal-sized fragments,
      // including a later release carrying cross-stream reader history.
      if (slots || recent_count) collect();
      publish(block);
      return;
    }
    auto node = retirement->allocations.extract(allocation.ptr);
    retirement->begin();
    lock.unlock();
    detail::DirectRetirement::submit(std::move(node.mapped()), retirement);
  }

  // Pin the node before dropping the index lock, including while queued
  // behind another user of the same address. Release only marks it dead.
  // The last handoff publishes a deferred release or rolls back a checkout.
  struct Handoff {
    Cache& cache;
    Allocation& block;
    std::unique_lock<std::mutex>& lock;

    Handoff(Cache& cache, Allocation& block, std::unique_lock<std::mutex>& lock)
        : cache(cache), block(block), lock(lock) {
      ++block.handoffs;
      lock.unlock();
    }
    Handoff(const Handoff&) = delete;
    Handoff& operator=(const Handoff&) = delete;

    ~Handoff() {
      if (!lock.owns_lock()) lock.lock();
      if (!--block.handoffs && !block.live) cache.retire(block, lock);
    }
  };

  // No index lock across validation or SDK calls. Keep the old ownership
  // until every wait succeeds so a retry can safely repeat the joins.
  void join(const Allocation& block, Stream target) {
    dependencies.join(target, block.primary, block.readers, caps.stream_query,
                      [this](Stream s) { validate(s); });
  }

  void adopt(Block& block, Stream target) {
    if (!block.lane || block.primary != target) {
      auto* dest = retain(block.region, target);
      drop(block);
      block.lane = dest;
    }
    block.primary = target;
    block.readers.clear();
  }

  void activate(Allocation& b, bool shared, std::size_t requested,
                detail::RawPoolClient* client, bool local = false) {
    if (client) {
      std::unique_lock<std::mutex> account;
      if (parallel.load(std::memory_order_relaxed))
        account = std::unique_lock<std::mutex>(*client->account_mutex);
      if (auto* stats = client->inline_stats) {
        stats->live_bytes += requested;
        ++stats->live_allocations;
        stats->peak_bytes = std::max(stats->peak_bytes, stats->live_bytes);
      }
      b.client = client;
      b.client_next = std::exchange(client->head, &b);
      if (b.client_next) b.client_next->client_prev = &b;
    }
    b.requested = requested;
    b.live = true;
    b.shared = shared;
    if (local || parallel.load(std::memory_order_relaxed))
      slots->charge(b.size);
    if (local) return;
    usage.requested_bytes += requested;
    ++usage.active_allocations;
    if (parallel.load(std::memory_order_relaxed)) return;
    usage.active_bytes += b.size;
    usage.peak_bytes = std::max(usage.peak_bytes, usage.active_bytes);
  }

  Allocation* checkout_direct(std::size_t bytes, Stream stream, bool shared,
                              detail::RawPoolClient* client) {
    auto node = detail::DirectAllocation::create(device_, context,
                                                 layout.physical(bytes));
    try {
      auto* ptr = layout.start(node->data);
      node->ptr = ptr;
      node->size = bytes;
      std::lock_guard<std::mutex> guard(mutex);
      // Allocate the map entry before moving the SDK allocation. Failed
      // rehashes must leave the cleanup node available to the catch path.
      auto& slot = retirement->allocations.try_emplace(ptr).first->second;
      assert(!slot);
      activate(*node, shared, bytes, client);
      node->primary = stream;
      slot = std::move(node);
      return slot.get();
    } catch (...) {
      retirement->begin();
      detail::DirectRetirement::submit(std::move(node), retirement);
      throw;
    }
  }

  Allocation* checkout(
      std::size_t bytes, Stream stream, bool shared,
      AllocationLifetime lifetime = AllocationLifetime::Temporary,
      std::optional<bool> owned_stream_capture = std::nullopt,
      bool* ready = nullptr, detail::RawPoolClient* client = nullptr) {
    if (!bytes) return nullptr;
    // Slots are published exactly once, before enabling parallel access.
    auto* local =
        parallel.load(std::memory_order_acquire) ? &slots->local() : nullptr;
    detail::PoolActivity::Call call(activity,
                                    local ? &local->activity : nullptr);
    if (lifetime != AllocationLifetime::Temporary &&
        lifetime != AllocationLifetime::Persistent)
      throw std::invalid_argument("invalid allocation lifetime");
    auto device = device_;
    detail::RequireExplicitStream(device, stream);
    bool capture = owned_stream_capture.value_or(false);
    std::optional<detail::DeviceScope> guard;
    if (owned_stream_capture.has_value()) {
      // The single-stream pool owns this stream through retirement.
      // Its binding cannot change. Check the current thread's context,
      // without re-querying the immutable stream owner on every hit.
      if ((caps.current_context || caps.stream_context) &&
          !owned_context.matches(device.index())) {
        const auto active = runtime::AllocationContext(device);
        if (!active.valid() || active.context != context.context)
          validate_context(stream);
      }
    } else {
      RequireEager(device);
      int current = -1;
      if (runtime_device_type() != device.type() ||
          runtime::GetDevice(&current) != runtime::kSuccess ||
          current != device.index())
        guard.emplace(device.type(), device.index(), true);
      validate(stream);
    }
    if (retirement) return checkout_direct(bytes, stream, shared, client);
    const auto size = layout.rounded(bytes);
    // Warm, reader-free hits on the owning stream require only host metadata.
    // They are valid even during native capture. Defer the SDK query until
    // the first miss, before considering fresh space or other streams.
    const bool ordinary = !capture && !ready;
    if (ordinary && local && lifetime == AllocationLifetime::Temporary) {
      Slot& slot = *local;
      std::lock_guard<std::mutex> guard(slot.mutex);
      auto* b = slot.block;
      if (b && !b->live && b->primary == stream && b->size == size) {
        activate(*b, shared, bytes, client, true);
        return b;
      }
    }
    std::unique_lock<std::mutex> lock(mutex);
    if (!slots && recent_count && ordinary && recent[0]->size == size &&
        recent[0]->primary == stream &&
        (!plan->capacity || lifetime == AllocationLifetime::Temporary)) {
      auto* b = recent[--recent_count];
      b->parked = false;
      activate(*b, shared, bytes, client);
      return b;
    }
    if (slots && !parallel.load(std::memory_order_relaxed)) {
      if (call.concurrent() && ordinary) {
        enable_parallel();
      } else if (recent_count && ordinary &&
                 lifetime == AllocationLifetime::Temporary) {
        for (unsigned i = 0; i < recent_count; ++i) {
          auto* b = recent[i];
          if (b->primary != stream || b->size < size) continue;
          if (b->size > size && b->lane->idle.largest()) break;
          recent[i] = recent[--recent_count];
          b->parked = false;
          if (b->size > size) {
            try {
              commit({b, b, false}, size, false, stream);
            } catch (...) {
              publish(*b);
              throw;
            }
          }
          activate(*b, shared, bytes, client);
          return b;
        }
        // Match a second stream's indexed block without evicting the first.
        auto it = general.lanes.find(stream);
        if (it != general.lanes.end()) {
          auto* b = it->second.idle.fit(size);
          if (b && b->size == size && b->readers.empty()) {
            unlink(*b);
            activate(*b, shared, bytes, client);
            return b;
          }
        }
      }
    }
    if (owned_stream_capture && !capture && caps.capture_query) {
      lock.unlock();
      runtime::CaptureState status;
      detail::Check(runtime::StreamGetCaptureState(stream, &status),
                    "query pool stream capture");
      capture = status != runtime::CaptureState::Detached;
      lock.lock();
    }
    collect();
    {
      auto available = [&](Region& region) {
        if (!capture)
          return region.available(size, stream, plan->prefer_handoff);
        // Capture may only consume memory that needs no SDK operation.
        auto lane = region.lanes.find(stream);
        if (lane != region.lanes.end()) {
          auto* b = lane->second.idle.fit(size);
          if (b && b->readers.empty()) return b;
        }
        // Stream capture can replay its warmed stream cache only. Untouched
        // capacity is a miss even though the Arena has reserved it already.
        return static_cast<Block*>(nullptr);
      };
      auto* block = plan->small(bytes, lifetime) ? available(small) : nullptr;
      if (!block) block = available(general);
      // A small live slice can pin a large segment across many drains.
      // Keep whole segments reusable or evictable. A miss still follows
      // the normal attributed OOM path, including its single exact retry.
      if (size < split_boundary && block && block->size >= split_boundary &&
          !block->before && !block->after)
        block = nullptr;
      if (block) {
        // A single ready extent needs neither a service-stream fence nor
        // a dependency event. A composite claim can include pending lanes.
        if (ready) *ready = !block->lane && block->size >= size;
        // An exact hit on the same lane has no split, wait or owner
        // transition. Its index removal and activation are one operation.
        if (block->size == size && block->lane && block->primary == stream &&
            block->readers.empty()) {
          unlink(*block);
          activate(*block, shared, bytes, client);
          return block;
        }
        const bool high = lifetime == AllocationLifetime::Persistent;
        auto selected = claim(*block, size, high, stream);
        try {
          if (selected.wait) {
            lock.unlock();
            selected.order(
                stream,
                [this](const Block& b, Stream target) { join(b, target); },
                [&](const auto& sources) {
                  for (auto source : sources) validate(source);
                  for (auto source : sources)
                    detail::OrderAfter(stream, source, caps.stream_query,
                                       &dependencies.events);
                });
            lock.lock();
          }
          if (page && !high && !capture && &block->region == &general)
            align_front(selected, size, page);
          auto& result = commit(selected, size, high, stream);
          activate(result, shared, bytes, client);
          return &result;
        } catch (...) {
          if (!lock.owns_lock()) lock.lock();
          rollback(selected);
          throw;
        }
      }
      if (capture) throw std::runtime_error("no capture-ready arena slice");
      if (plan->capacity) {
        MemoryPoolStats space;
        snapshot_space(space);
        if (space.free_bytes < size)
          ++usage.capacity_misses;
        else
          ++usage.layout_misses;
        throw std::bad_alloc();
      }
    }

    // OnDemand adds disjoint segments to the same spatial index. A
    // growing shape can leave reusable tail space on its own stream.
    auto segment = general.largest();
    lock.unlock();
    std::byte* data = nullptr;
    detail::NativeSegment physical;
    try {
      validate(backing->stream());
      const auto growth = detail::PlanGrowth(device_, size, segment, layout);
      if (growth.reclaim_idle) drain();
      // Avoid a speculative tail that could pin a new large segment.
      segment = split_boundary && growth.bytes >= split_boundary
                    ? size
                    : growth.bytes;
      try {
        data = segments->allocate(physical, segment, layout, true);
      } catch (const detail::Exhausted&) {
        drain();
        // LocalFirst may have protected the last idle fragment on a
        // different lane. A live sibling prevents returning its segment
        // to the SDK, but after the fence this slice is ready to use.
        lock.lock();
        if (auto* idle = general.ready.fit(size)) {
          auto selected = claim(*idle, size, false, stream);
          try {
            auto& result =
                commit(selected, size,
                       lifetime == AllocationLifetime::Persistent, stream);
            activate(result, shared, bytes, client);
            if (ready) *ready = true;
            return &result;
          } catch (...) {
            rollback(selected);
            throw;
          }
        }
        lock.unlock();
        segment = size;
        data = segments->allocate(physical, size, layout, false);
      }
      if (segments->asynchronous())
        detail::OrderAfter(stream, backing->stream(), caps.stream_query,
                           &dependencies.events);
      lock.lock();
      if (recent_count) collect();  // A release could overlap SDK growth.
      auto& b = blocks.try_emplace(data, data, segment, general).first->second;
      adopt(b, stream);
      auto& result =
          segment > size
              ? commit({&b, &b, false}, size,
                       lifetime == AllocationLifetime::Persistent, stream)
              : b;
      // Even for high-end placement, b remains the leftmost fragment.
      b.segment = std::exchange(physical, {});
      activate(result, shared, bytes, client);
      return &result;
    } catch (...) {
      if (lock.owns_lock()) {
        auto it = blocks.find(data);
        if (it != blocks.end()) {
          drop(it->second);
          blocks.erase(it);
        }
        lock.unlock();
      }
      if (physical.address) {
        segments->release(physical);
      }
      throw;
    }
  }

  // Live records have stable addresses, including during map rehash and
  // stream handoff. The last lease returns the record before it can merge.
  struct Owner {
    std::shared_ptr<Cache> cache;
    Allocation* record;
    void operator()(std::byte* ptr) noexcept {
      if (ptr) cache->release(ptr, true, false, nullptr, record);
      cache.reset();
    }
  };

  // Validate the actual owner, not the public address of a possibly offset
  // view. Never infer ownership from a coincidentally equal device pointer.
  std::byte* base_of(const Storage& storage) const {
    auto* lease = std::get_deleter<Owner>(storage.owner_);
    if (!lease) {
      if (auto* client = std::get_deleter<detail::ClientLease>(storage.owner_))
        lease = std::get_deleter<Owner>(client->owner);
    }
    if (!lease || lease->cache.get() != this || storage.device() != device_)
      throw std::invalid_argument("storage not allocated by this pool");
    auto* record = lease->record;
    auto* base = record ? record->ptr : nullptr;
    const auto bytes = record ? record->requested : 0;
    auto start = reinterpret_cast<std::uintptr_t>(base);
    auto addr = reinterpret_cast<std::uintptr_t>(storage.data());
    if (addr < start || addr - start > bytes ||
        storage.capacity() > bytes - (addr - start))
      throw std::invalid_argument("storage outside allocation");
    return base;
  }

  std::shared_ptr<std::byte> lease(std::shared_ptr<Cache>, std::size_t, Stream,
                                   AllocationLifetime);

  void use(std::byte* ptr, Stream stream, bool exclusive,
           const runtime::GraphContext* copy = nullptr) {
    if (!ptr) return;
    detail::PoolActivity::Call call(activity);
    auto device = device_;
    RequireEager(device);
    detail::RequireExplicitStream(device, stream);
    std::unique_lock<std::mutex> lock(mutex);
    auto& block = find(ptr);
    Handoff handoff(*this, block, lock);
    std::lock_guard<std::mutex> order(block.order);
    // Only inside a validated copy submission. The queue already verified
    // stream identity, active context and capture. Never skip a reader join.
    if (copy && stream == block.primary &&
        (!exclusive || block.readers.empty()) &&
        (context.matches(*copy) ||
         (!caps.current_context && !caps.stream_context)))
      return;
    {
      detail::DeviceScope guard(device.type(), device.index(), true);
      validate(stream);
      if (!exclusive) {
        dependencies.read(stream, block.primary, block.readers,
                          caps.stream_query, [this](Stream s) { validate(s); });
        return;
      }
      join(block, stream);
    }
    lock.lock();
    if (retirement) {
      block.primary = stream;
      block.readers.clear();
    } else {
      adopt(static_cast<Block&>(block), stream);
    }
  }

  std::size_t deactivate(Allocation& block, bool shared,
                         detail::RawPoolClient* client) {
    if (block.shared != shared || block.client != client)
      throw std::invalid_argument("allocation belongs to a different owner");
    const auto requested = block.requested;
    if (client) {
      std::unique_lock<std::mutex> account;
      if (parallel.load(std::memory_order_relaxed))
        account = std::unique_lock<std::mutex>(*client->account_mutex);
      if (auto* stats = client->inline_stats) {
        stats->live_bytes -= requested;
        --stats->live_allocations;
      }
      if (block.client_prev)
        block.client_prev->client_next = block.client_next;
      else
        client->head = block.client_next;
      if (block.client_next) block.client_next->client_prev = block.client_prev;
      block.client = nullptr;
      block.client_next = block.client_prev = nullptr;
    }
    block.live = false;
    if (parallel.load(std::memory_order_relaxed))
      slots->active.fetch_sub(block.size, std::memory_order_relaxed);
    return requested;
  }

  std::size_t release(std::byte* ptr, bool shared, bool ready = false,
                      detail::RawPoolClient* client = nullptr,
                      Allocation* record = nullptr) {
    if (!ready && parallel.load(std::memory_order_acquire)) {
      Slot& slot = slots->local();
      std::lock_guard<std::mutex> guard(slot.mutex);
      auto* b = slot.block;
      if (b && b->ptr == ptr && b->live) return deactivate(*b, shared, client);
    }
    std::unique_lock<std::mutex> lock(mutex);
    // In parallel mode the index lookup also collects a foreign slot.
    if (record && parallel.load(std::memory_order_relaxed)) record = nullptr;
    if (!slots && client && client->head && client->head->ptr == ptr)
      record = client->head;
    auto& active = record ? *record : find(ptr);
    auto requested = deactivate(active, shared, client);
    usage.requested_bytes -= requested;
    if (!parallel.load(std::memory_order_relaxed))
      usage.active_bytes -= active.size;
    --usage.active_allocations;
    if (retirement) {
      if (!active.handoffs) retire(active, lock);
      return requested;
    }
    auto& block = static_cast<Block&>(active);
    if (ready && !block.handoffs && block.readers.empty() &&
        block.primary == backing->stream()) {
      drop(block);
      block.primary = {};
    }
    // A synchronous Arena with just a free suffix will choose this same
    // prefix again for a temporary of equal rounded size. Defer coalescing
    // until a miss. Keep the lane and both address nodes for a hit.
    if (plan->capacity && device_.type() == Device::Type::kCpu &&
        !plan->small_bytes && block.ptr == general.base && block.lane &&
        !block.handoffs && block.readers.empty() &&
        block.size + general.ready_bytes == plan->capacity) {
      block.parked = true;
      recent[recent_count++] = &block;
      return requested;
    }
    // With a single whole OnDemand segment there is no alternative fit
    // or neighbour. Defer indexing until a miss, trim or inspection.
    if (plan->policy == MemoryPoolPolicy::OnDemand && blocks.size() == 1 &&
        block.segment.address && block.lane && !block.handoffs &&
        block.readers.empty()) {
      block.parked = true;
      recent[recent_count++] = &block;
      return requested;
    }
    if (slots && !block.handoffs && block.lane && block.readers.empty()) {
      if (!parallel.load(std::memory_order_relaxed)) {
        // In serial mode join newly adjacent spans before caching.
        auto adjacent = [&](Block* b) {
          return b && b->parked && b->lane == block.lane;
        };
        if (adjacent(block.before) || adjacent(block.after)) collect();
        if (recent_count == 1 && recent[0]->lane == block.lane) collect();
        if (recent_count < 2) {
          auto& span = coalesce(block);
          span.parked = true;
          recent[recent_count++] = &span;
          return requested;
        }
      } else {
        // Adjacent slots can belong to concurrent users of the same stream.
        // Keep their exact sizes until collect() joins all idle neighbours
        // before any indexed search, accounting snapshot or reclamation.
        Slot& slot = slots->local();
        std::lock_guard<std::mutex> guard(slot.mutex);
        if (!slot.block) {
          slot.block = &block;
          block.parked = true;
          slots->mask |= 1u << (&slot - slots->entries);
          return requested;
        }
      }
    }
    if (!block.handoffs) retire(block, lock);
    return requested;
  }

  void retire_stream(Stream stream) {
    const auto device = device_;
    RequireEager(device);
    detail::RequireExplicitStream(device, stream);
    detail::PoolActivity::Stop stop(activity, [this] {
      if (parallel.load(std::memory_order_acquire))
        for (const auto& slot : slots->entries)
          if (slot.activity.calls.load()) return false;
      return true;
    });
    detail::DeviceScope guard(device.type(), device.index(), true);
    validate(stream);
    // Calls that might be changing reader lists or rolling back a claim
    // have all exited. Concurrent releases may only remove live owners.
    {
      std::lock_guard<std::mutex> lock(mutex);
      collect();
      auto check = [stream](const Allocation& b) {
        if (b.live && (b.primary == stream ||
                       std::find(b.readers.begin(), b.readers.end(), stream) !=
                           b.readers.end()))
          throw std::logic_error("stream still owns live pool allocations");
      };
      if (retirement) {
        for (const auto& entry : retirement->allocations) check(*entry.second);
      } else {
        for (const auto& entry : blocks) check(entry.second);
      }
    }
    drain();
    // A completion observer must never wait for its own deferred work.
    if (retirement && retirement->pending())
      throw std::logic_error("drain pending direct releases before retirement");
  }

  // Preserve native failures for the enclosing queue's physical cleanup.
  struct FailedCheckpoint {
    runtime::Error status;
    runtime::Error cleanup = runtime::kSuccess;
  };

  // A failed record leaves the stream unsealed. A failed wait keeps
  // the recorded event. Never retry destruction of a consumed event.
  void finish_checkpoints(bool disposing) {
    for (auto& entry : checkpoints) validate(entry.first);
    auto check = [disposing](runtime::Error status, const char* operation) {
      if (status == runtime::kSuccess) return;
      if (disposing) throw FailedCheckpoint{status};
      detail::Check(status, operation);
    };
    for (auto& [stream, event] : checkpoints) {
      if (event) continue;
      runtime::Event next{};
      check(runtime::EventCreate(&next), "create completion event");
      const auto status = runtime::EventRecord(next, stream);
      if (status != runtime::kSuccess) {
        const auto close = runtime::EventDestroy(next);
        if (disposing) throw FailedCheckpoint{status, close};
        detail::Check(status, "record completion event");
      }
      event = next;
    }
    auto cleanup = runtime::kSuccess;
    while (!checkpoints.empty()) {
      auto it = checkpoints.begin();
      auto event = it->second;
      check(runtime::EventSynchronize(event), "wait for completion event");
      checkpoints.erase(it);
      const auto status = runtime::EventDestroy(event);
      if (cleanup == runtime::kSuccess) cleanup = status;
      if (disposing && status != runtime::kSuccess)
        detail::PhysicalPhase::report(status, 0);
    }
    if (cleanup != runtime::kSuccess) {
      if (!disposing) detail::Check(cleanup, "destroy completion event");
      std::fputs("MultiStreamMemoryPool event destruction failed\n", stderr);
    }
  }

  // A client can go away while another thread is checking out one of
  // its returned slices. Keep its stream alive through waits and rollback.
  // The drain mutex protects checkpoint references. The index mutex protects
  // the transition from stream-ordered to ready, never the SDK fence.
  std::list<Stream> closing;

  bool detach_stream(Stream s) {
    std::unique_lock<std::mutex> drain(drain_mutex, std::try_to_lock);
    if (!drain || checkpoints.count(s)) return false;
    std::lock_guard<std::mutex> lock(mutex);
    collect();
    for (auto& entry : blocks) {
      auto& b = entry.second;
      if (b.handoffs || (!b.live && !b.indexed)) return false;
      if ((b.primary == s && (b.live || !b.readers.empty())) ||
          std::find(b.readers.begin(), b.readers.end(), s) != b.readers.end())
        return false;
    }
    auto* ready =
        detach_idle([s](const Block& b) { return b.lane && b.primary == s; });
    restore_idle(ready, true);
    return true;
  }

  void close_streams(std::list<Stream>& pending) {
    // Requeue before leaving, including on context or fence failure.
    // The nodes were allocated when the clients joined the arena.
    struct KeepPending {
      Cache& cache;
      std::list<Stream>& pending;
      ~KeepPending() {
        if (pending.empty()) return;
        std::lock_guard<std::mutex> lock(cache.mutex);
        cache.closing.splice(cache.closing.end(), pending);
      }
    } keep{*this, pending};
    detail::PoolCleanupScope guard(device_, context);
    for (auto it = pending.begin(); it != pending.end();) {
      auto s = *it;
      detail::Check(runtime::StreamSynchronize(s), "fence retired pool stream");
      if (!detach_stream(s)) {
        ++it;
        continue;
      }
      it = pending.erase(it);
      auto status = runtime::StreamDestroy(s);
      if (status != runtime::kSuccess) detail::PhysicalPhase::report(status, 0);
      detail::Check(status, "destroy retired pool stream");
    }
  }

  void release_ready_segments(std::unique_lock<std::mutex>& lock,
                              bool disposing) {
    // Synchronous returns are already ready and never appear in the
    // checkpoint list. Evict only fully coalesced, unclaimed roots.
    auto* whole = detach_idle(
        [](const Block& b) { return !b.lane && !b.before && !b.after; });
    while (whole) {
      lock.unlock();
      try {
        if (!disposing) segments->check_before_release();
      } catch (...) {
        lock.lock();
        restore_idle(whole, false);
        throw;
      }
      lock.lock();
      auto* b = whole;
      whole = b->next;
      auto segment = std::exchange(b->segment, {});
      blocks.erase(b->ptr);
      lock.unlock();
      segments->release(segment);
      lock.lock();
    }
    if (!disposing) segments->check_diagnostics();
  }

  // Serialize checkpoint retries, but leave the cache available while
  // waiting. Only blocks detached before recording belong to this drain.
  void drain(bool disposing = false) {
    RequireEager(device_);
    // Check before detaching any blocks, even on an empty trim.
    if (backing)
      validate_context(backing->stream());
    else if (context.valid() && !context.matches(CheckedContext(
                                    runtime::AllocationContext(device_))))
      throw std::invalid_argument("foreign pool context");
    if (retirement)
      detail::Check(retirement->retry(), "retry direct allocation cleanup");
    std::unique_lock<std::mutex> drain_lock(drain_mutex);
    auto status = dependencies.events.clear();
    if (status != runtime::kSuccess) {
      if (!disposing) detail::Check(status, "destroy stream dependency");
      detail::PhysicalPhase::report(status, 0);
      std::fputs("MultiStreamMemoryPool event destruction failed\n", stderr);
    }
    if (!checkpoints.empty()) finish_checkpoints(disposing);
    std::unique_lock<std::mutex> lock(mutex);
    collect();
    const bool has_retired =
        general.retired.largest() || small.retired.largest();
    if (dirty && has_retired && device_.type() != Device::Type::kCpu) {
      decltype(checkpoints) next;
      for (auto& entry : blocks) {
        auto& block = entry.second;
        if (!block.indexed || !block.lane) continue;
        next.try_emplace(block.primary);
        for (auto reader : block.readers) next.try_emplace(reader);
      }
      checkpoints.swap(next);
    }
    dirty = false;
    if (has_retired) {
      auto* pending = detach_idle([](const Block& b) { return b.lane; });
      if (!checkpoints.empty()) {
        lock.unlock();
        try {
          finish_checkpoints(disposing);
        } catch (...) {
          lock.lock();
          restore_idle(pending, false);
          throw;
        }
        lock.lock();
      }
      restore_idle(pending, true);
    }
    if (segments) release_ready_segments(lock, disposing);
    if (!closing.empty()) {
      std::list<Stream> pending_streams;
      pending_streams.splice(pending_streams.end(), closing);
      lock.unlock();
      drain_lock.unlock();
      close_streams(pending_streams);
    }
  }

  static void dispose(Cache* state) noexcept {
    state->destroy = reclaim;
    if (!detail::Reclaimer::Scope::defer(state, state->device_,
                                         state->retained()))
      reclaim(state);
  }

  // After a successful submission retry only the fence. An SDK free
  // returning an error may have consumed the pointer and is never replayed.
  enum class Release { Owned, Submitted, Uncertain };
  Release release_state = Release::Owned;
  runtime::Error release_error = static_cast<runtime::Error>(1);
  void* arena = nullptr;

  void close_arena() {
    if (!arena) return;
    if (release_state == Release::Uncertain)
      throw FailedCheckpoint{release_error};
    if (release_state == Release::Owned) {
      detail::Check(runtime::StreamSynchronize(backing->stream()),
                    "drain arena backing");
      release_state = Release::Uncertain;
      const auto stream = backing->stream();
      auto status =
          runtime::FreePhysical(arena, async_reservation() ? &stream : nullptr);
      if (status != runtime::kSuccess) {
        release_error = status;
        throw FailedCheckpoint{status};
      }
      release_state = Release::Submitted;
    }
    if (async_reservation())
      detail::Check(runtime::StreamSynchronize(backing->stream()),
                    "confirm arena release");
    arena = nullptr;
  }

  static void reclaim(detail::ReclaimNode* node) noexcept {
    auto* state = static_cast<Cache*>(node);
    if (cleanup(state)) return;
    if (state->reservation.physical_bytes())
      state->reservation.retain(state);
    else
      state->private_retirement.retain(state);
  }

  static bool cleanup(Cache* state) noexcept {
    std::optional<detail::PhysicalPhase> phase;
    if (state->device_.type() != Device::Type::kCpu) phase.emplace();
    try {
      auto device = state->device_;
      detail::PoolCleanupScope guard(device, state->context);
      if (state->plan && (!state->plan->capacity || state->arena))
        state->drain(true);
      if (state->usage.active_allocations)
        throw std::logic_error("pool still has live allocations");
      state->close_arena();
      if (state->backing)
        detail::Check(state->backing->close(), "drain pool service stream");
      delete state;
      return true;
    } catch (FailedCheckpoint error) {
      detail::PhysicalPhase::report(error.status, state->retained());
      if (error.cleanup != runtime::kSuccess)
        detail::PhysicalPhase::report(error.cleanup, 0);
      std::fprintf(stderr,
                   "MultiStreamMemoryPool retains resources: checkpoint "
                   "error=%lld\n",
                   static_cast<long long>(error.status));
    } catch (const detail::NativeError& error) {
      detail::PhysicalPhase::report(error.status, state->retained());
      std::fprintf(stderr, "MultiStreamMemoryPool retains resources: %s\n",
                   error.what());
    } catch (const std::exception& error) {
      detail::PhysicalPhase::report(static_cast<runtime::Error>(1),
                                    state->retained());
      std::fprintf(stderr, "MultiStreamMemoryPool retains resources: %s\n",
                   error.what());
    } catch (...) {
      detail::PhysicalPhase::report(static_cast<runtime::Error>(1),
                                    state->retained());
      std::fputs(
          "MultiStreamMemoryPool retains resources after cleanup failure\n",
          stderr);
    }
    return false;
  }

  detail::ArenaReservation<Cache> reservation;
  detail::PrivatePoolRetirement<Cache> private_retirement;
  const Device device_;
  const detail::PoolLayout layout;
  std::size_t page = 0;
  std::size_t split_boundary = 0;
  std::optional<ServiceStream> backing;
  std::optional<detail::SegmentProvider> segments;
  detail::StreamDependencies dependencies;
  runtime::ExtensionCapabilities caps;
  runtime::GraphContext context;
  runtime::generated_detail::DefaultErrorRuntime::OwnedStreamContext
      owned_context;
  std::mutex mutex;
  std::optional<detail::AllocationPlan> plan;
  detail::PoolActivity activity;
  std::shared_ptr<detail::DirectRetirement> retirement;
  MemoryPoolStats usage{};
  std::mutex drain_mutex;
  std::map<Stream, runtime::Event> checkpoints;
};

const std::atomic<bool>* detail::RawPoolClient::parallel_mode() const {
  auto& cache = *pool->state_->cache;
  return cache.slots ? &cache.parallel : nullptr;
}
std::mutex& detail::RawPoolClient::mutex() const {
  return pool->state_->cache->mutex;
}

detail::RawPoolClient::~RawPoolClient() {
  // No callers remain. Each release unlinks before a possible coalescence.
  while (head) release(head->ptr);
}
std::byte* detail::RawPoolClient::allocate(std::size_t n, Stream s,
                                           AllocationLifetime lifetime) {
  return pool->state_->cache
      ->checkout(n, s, false, lifetime, std::nullopt, nullptr, this)
      ->ptr;
}
std::size_t detail::RawPoolClient::release(void* p) {
  return pool->state_->cache->release(static_cast<std::byte*>(p), false, false,
                                      this);
}

MultiStreamMemoryPool::State::State(Device device, MemoryPoolOptions options) {
  detail::DeviceScope guard(device.type(), device.index(), true);
  RequireEager(device);
  detail::RequirePoolIdentity(device.type(), options.policy);
  auto candidate = std::make_unique<Cache>(device, options);
  if (options.policy == MemoryPoolPolicy::Arena) {
    cache =
        detail::ArenaReservation<Cache>::acquire(std::move(candidate), options);
    return;
  }
  if (options.device_budget_bytes)
    throw std::invalid_argument("device budgets require Arena");
  candidate->private_retirement.bind(options.policy);
  candidate->initialize(options, 0);
  cache = {candidate.release(), Cache::dispose};
}

MultiStreamMemoryPool::MultiStreamMemoryPool(Device device)
    : MultiStreamMemoryPool(device,
                            detail::DefaultMemoryOptions(device.type())) {}

MultiStreamMemoryPool::MultiStreamMemoryPool(Device device,
                                             MemoryPoolOptions options)
    : state_(std::make_unique<State>(device, options)) {}

MultiStreamMemoryPool::MultiStreamMemoryPool(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

std::unique_ptr<MultiStreamMemoryPool> MultiStreamMemoryPool::client_(
    Device d, void* key, Stream stream, std::optional<std::size_t> alignment) {
  return stream_client_(d, key, stream, alignment, true);
}

std::unique_ptr<MultiStreamMemoryPool> MultiStreamMemoryPool::stream_client_(
    Device d, void* key, Stream stream, std::optional<std::size_t> alignment,
    bool implicit) {
  std::unique_ptr<MultiStreamMemoryPool> client;
  if (implicit && d.type() == Device::Type::kCpu) {
    // Host memory is not subject to the accelerator reservation policy.
    auto state = std::make_unique<State>();
    state->cache = detail::ArenaReservation<State::Cache>::existing(d, key);
    if (!state->cache) return {};
    client.reset(new MultiStreamMemoryPool(std::move(state)));
  } else {
    auto options =
        implicit ? detail::ConfiguredMemoryOptions() : MemoryPoolOptions{};
    options.policy = MemoryPoolPolicy::Arena;
    options.alignment_bytes = alignment;
    client = std::make_unique<MultiStreamMemoryPool>(d, options);
  }
  if (client->state_->cache->context.context != key)
    throw std::runtime_error("pool stream context changed");
  if (alignment && *alignment != client->alignment_bytes())
    throw std::invalid_argument("conflicting shared arena alignment");
  if (stream) client->state_->owned.push_back(stream);
  return client;
}

void* MultiStreamMemoryPool::context_() const {
  return state_->cache->context.context;
}

runtime::Error MultiStreamMemoryPool::retry_cleanup_(Device device,
                                                     void* context) {
  return retry_policy_(device, context,
                       detail::DefaultMemoryOptions(device.type()).policy);
}

runtime::Error MultiStreamMemoryPool::retry_policy_(Device device,
                                                    void* context,
                                                    MemoryPoolPolicy policy) {
  if (policy == MemoryPoolPolicy::Arena)
    return detail::ArenaReservation<State::Cache>::retry(device, context);
  return detail::PrivatePoolRetirement<State::Cache>::retry(device, context,
                                                            policy);
}

runtime::Error MultiStreamMemoryPool::retry_cleanup(Device d,
                                                    MemoryPoolPolicy policy) {
  detail::DeviceScope guard(d.type(), d.index(), true);
  RequireEager(d);
  auto context = CheckedContext(runtime::AllocationContext(d));
  return retry_policy_(d, context.context, policy);
}

runtime::Stream MultiStreamMemoryPool::service_stream_() const {
  return state_->cache->backing->stream();
}

// A raw client owns its stream and may destroy it immediately after FreeAsync.
// Transfer the dependency to the pool stream before publishing the slice.
void MultiStreamMemoryPool::validate_client_stream_(Stream stream) const {
  if (stream) state_->cache->validate(stream);
}
void MultiStreamMemoryPool::order_(Stream stream, bool returning) {
  auto& c = *state_->cache;
  const auto service = service_stream_();
  detail::OrderAfter(returning ? service : stream, returning ? stream : service,
                     c.caps.stream_query, &c.dependencies.events);
}

std::byte* MultiStreamMemoryPool::borrow_(
    std::size_t bytes, Stream s, std::optional<bool> owned_stream_capture,
    bool* ready) {
  auto* record =
      state_->cache->checkout(bytes, s, true, AllocationLifetime::Temporary,
                              owned_stream_capture, ready);
  return record ? record->ptr : nullptr;
}

void MultiStreamMemoryPool::return_slice_(void* ptr, bool ready) noexcept {
  state_->cache->release(static_cast<std::byte*>(ptr), true, ready);
}

void MultiStreamMemoryPool::close_client_() noexcept {
  auto& c = *state_->cache;
  auto& owned = state_->owned;
  if (owned.empty()) return;
  try {
    c.close_streams(owned);
  } catch (...) {
    detail::PhysicalPhase::report(static_cast<runtime::Error>(1), 0);
  }
}

std::size_t MultiStreamMemoryPool::alignment_bytes() const noexcept {
  return state_->cache->layout.alignment;
}

MemoryPoolStats MultiStreamMemoryPool::stats() const {
  auto& c = *state_->cache;
  std::lock_guard<std::mutex> lock(c.mutex);
  c.collect();
  auto snapshot = c.usage;
  if (c.parallel.load(std::memory_order_relaxed)) {
    snapshot.active_bytes = c.slots->active.load(std::memory_order_relaxed);
    snapshot.peak_bytes = c.slots->peak.load(std::memory_order_relaxed);
  }
  snapshot.capacity_bytes = c.plan->capacity;
  c.reservation.snapshot(snapshot);
  c.snapshot_space(snapshot);
  snapshot.fragments =
      c.retirement ? c.retirement->allocations.size() : c.blocks.size();
  snapshot.largest_free = std::max(c.small.largest(), c.general.largest());
  return snapshot;
}

MultiStreamMemoryPool::~MultiStreamMemoryPool() noexcept = default;

std::byte* MultiStreamMemoryPool::allocate(std::size_t bytes, Stream stream) {
  auto* record = state_->cache->checkout(bytes, stream, false);
  return record ? record->ptr : nullptr;
}

std::shared_ptr<std::byte> MultiStreamMemoryPool::allocate_shared(
    std::size_t bytes, Stream stream) {
  return allocate_shared(bytes, stream, AllocationLifetime::Temporary);
}

std::shared_ptr<std::byte> MultiStreamMemoryPool::allocate_shared(
    std::size_t bytes, Stream stream, AllocationLifetime lifetime) {
  return state_->cache->lease(state_->cache, bytes, stream, lifetime);
}

std::unique_ptr<Allocator> MultiStreamMemoryPool::allocator(
    Stream stream, AllocationLifetime lifetime) {
  struct Bound final : StreamBoundAllocator {
    Stream allocation_stream() const noexcept override { return stream; }
    std::shared_ptr<State::Cache> cache;
    Stream stream{};
    AllocationLifetime lifetime;
    Storage allocate(Device device, std::size_t bytes) override {
      if (device != cache->device_)
        throw std::invalid_argument("allocator device mismatch");
      auto owner = cache->lease(cache, bytes, stream, lifetime);
      auto* data = owner.get();
      if (!bytes)
        owner = std::shared_ptr<std::byte>(nullptr,
                                           State::Cache::Owner{cache, nullptr});
      auto kind = device.type() == Device::Type::kCpu ? MemoryKind::Host
                                                      : MemoryKind::Device;
      return Storage::import(device, data, bytes, std::move(owner), kind);
    }
  };
  auto result = std::make_unique<Bound>();
  result->cache = state_->cache;
  result->stream = stream;
  result->lifetime = lifetime;
  return result;
}

std::shared_ptr<std::byte> MultiStreamMemoryPool::State::Cache::lease(
    std::shared_ptr<Cache> cache, std::size_t bytes, Stream stream,
    AllocationLifetime lifetime) {
  auto* record = checkout(bytes, stream, true, lifetime);
  if (!record) return {};
  return {record->ptr, Owner{std::move(cache), record}};
}

void MultiStreamMemoryPool::use_for_copy(std::byte* ptr, runtime::Stream stream,
                                         Access access,
                                         const runtime::GraphContext& context) {
  state_->cache->use(ptr, stream, access == Access::ReadWrite, &context);
}

void Storage::record_stream(runtime::Stream stream, Access access) const {
  record_access(stream, access, nullptr);
}

void Storage::record_access(runtime::Stream stream, Access access,
                            const runtime::GraphContext* copy) const {
  if (!valid() || (access != Access::ReadOnly && access != Access::ReadWrite) ||
      (access == Access::ReadWrite && access_ != Access::ReadWrite))
    throw std::invalid_argument("invalid storage access");
  detail::RequireExplicitStream(device_, stream);
  if (!bytes_) return;
  if (auto* lease = std::get_deleter<detail::ClientLease>(owner_)) {
    auto base = reinterpret_cast<std::uintptr_t>(lease->owner.get());
    auto ptr = reinterpret_cast<std::uintptr_t>(data());
    if (ptr < base || ptr - base > lease->bytes ||
        bytes_ > lease->bytes - (ptr - base))
      throw std::invalid_argument("storage outside client allocation");
    lease->order(lease->account.get(), device_, lease->owner.get(), stream,
                 access, copy);
    return;
  }
  using Owner = MultiStreamMemoryPool::State::Cache::Owner;
  if (auto* lease = std::get_deleter<Owner>(owner_)) {
    auto& pool = *lease->cache;
    pool.use(pool.base_of(*this), stream, access == Access::ReadWrite, copy);
    return;
  }
  if (device_.type() == Device::Type::kCpu) return;
  // Opaque imports have no RT ordering authority. Their existing blocking
  // copy contract requires the caller to make both endpoints ready.
  if (copy)
    (void)try_order_default(stream, access);
  else
    order_default(stream, access);
}

void MultiStreamMemoryPool::record_use(const Storage& s, Stream stream) {
  record_use(state_->cache->base_of(s), stream);
}

void MultiStreamMemoryPool::acquire(const Storage& s, Stream stream) {
  if (s.access() != Access::ReadWrite)
    throw std::invalid_argument("cannot acquire read-only storage for writing");
  acquire(state_->cache->base_of(s), stream);
}

void MultiStreamMemoryPool::record_use(std::byte* ptr, Stream stream) {
  state_->cache->use(ptr, stream, false);
}

void MultiStreamMemoryPool::acquire(std::byte* ptr, Stream stream) {
  state_->cache->use(ptr, stream, true);
}

void MultiStreamMemoryPool::release(std::byte* ptr) {
  if (!ptr) return;
  RequireEager(state_->cache->device_);
  state_->cache->release(ptr, false);
}

void MultiStreamMemoryPool::trim() {
  detail::PoolActivity::Call call(state_->cache->activity);
  auto device = state_->cache->device_;
  detail::DeviceScope guard(device.type(), device.index(), true);
  state_->cache->drain();
}

void MultiStreamMemoryPool::retire_stream(Stream stream) {
  state_->cache->retire_stream(stream);
}

PoolFreeDiagnostics MultiStreamMemoryPool::free_diagnostics() const {
  if (state_->cache->retirement)
    return state_->cache->retirement->diagnostics();
  return state_->cache->segments ? state_->cache->segments->diagnostics()
                                 : PoolFreeDiagnostics{};
}

}  // namespace infini::rt
