#pragma once

#include <infini/rt.h>
#include <infini/rt/memory_manager.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "free_extents.h"
#include "segment_provider.h"

namespace infini::rt::detail {

// Named deleter for managed Storage. Preserve the pool's allocation token
// through client accounting without registering addresses or changing Storage.
struct ClientLease {
  std::shared_ptr<void> account;
  std::shared_ptr<std::byte> owner;
  std::size_t bytes;
  void (*retire)(void*, std::size_t) noexcept;
  void (*order)(void*, Device, std::byte*, runtime::Stream, Access,
                const runtime::GraphContext*);
  void operator()(std::byte*) noexcept {
    owner.reset();  // Release the allocation before taking the account lock.
    retire(account.get(), bytes);
    account.reset();
  }
};

// The cache mutex protects the address and spatial indexes. Detached
// slot occupants serialize changes to live/requested/owner with the slot
// lock. Only the index owner can change adjacency or lane. A claim
// removes every selected fragment from all indexes, keeping its dependencies
// intact until the caller either confirms all waits or returns the claim.
struct PoolSpace {
  using Stream = runtime::Stream;
  struct Region;
  struct Lane;
  // Shared live ownership and stream ordering. Only reusable blocks carry
  // spatial indexes. The immutable pool policy selects the concrete type.
  struct Allocation {
    std::byte* ptr = nullptr;
    std::size_t size = 0, requested = 0;
    Stream primary{};
    bool shared = false, live = false;
    // In parallel mode the account mutex protects this list across slots.
    RawPoolClient* client = nullptr;
    Allocation *client_prev = nullptr, *client_next = nullptr;
    std::vector<Stream> readers;
    std::mutex order;
    std::size_t handoffs = 0;
  };
  struct Block : Allocation {
    Block(std::byte* data, std::size_t bytes, Region& r) : region(r) {
      ptr = data;
      size = bytes;
    }
    Region& region;
    Lane* lane = nullptr;
    bool indexed = false, parked = false, migratable = false;
    Block *before = nullptr, *after = nullptr, *next = nullptr;
    NativeSegment segment;
    ExtentLink<Block> local, global;

    // Only the head of a multi-fragment free run carries its aggregate
    // length and exclusive end. Links never cross SDK segment boundaries.
    Block* tail = nullptr;
    std::size_t length = 0, end = 0;
    ExtentLink<Block> by_length, by_end, by_migration;
  };

  using Blocks = std::unordered_map<std::byte*, Block>;
  struct Lane {
    explicit Lane(std::size_t limit) : idle(limit) {}
    FreeExtents<Block, &Block::local> idle, whole{SIZE_MAX};
    std::size_t owners = 0;
  };

  struct Region {
    using Index = FreeExtents<Block, &Block::global>;
    using Lengths = FreeExtents<Block, &Block::by_length, &Block::length>;
    using Ends = FreeExtents<Block, &Block::by_end, &Block::end>;
    struct Indexes {
      Index ready{SIZE_MAX}, retired{SIZE_MAX};
      FreeExtents<Block, &Block::by_migration> movable{SIZE_MAX};
    };
    // Disjoint trees reuse the same intrusive links. Only an opt-in
    // OnDemand pool creates the second set of region roots.
    struct Protected : Indexes {
      explicit Protected(std::size_t bytes) : boundary(bytes) {}
      const std::size_t boundary;
    };
    Indexes regular;
    std::unique_ptr<Protected> whole;
    Lengths runs{SIZE_MAX};
    Ends ends{SIZE_MAX};
    std::unordered_map<Stream, Lane> lanes;
    // One detached metadata node per region amortizes alternating tensor
    // sizes without retaining device memory or a high-water-mark slab.
    Blocks::node_type spare;
    std::byte* base = nullptr;
    // Count each idle fragment once, independent of its secondary indexes.
    std::size_t ready_bytes = 0, pending_bytes = 0;
    bool keep_local = false;

    void protect(std::size_t bytes) {
      if (bytes) whole = std::make_unique<Protected>(bytes);
    }

    void init(std::byte* start, std::size_t bytes) {
      base = start;
      regular.ready = Index(bytes);
      regular.retired = Index(bytes);
      runs = Lengths(bytes);
      ends = Ends(bytes);
    }

    std::size_t largest(std::size_t below = 0) const {
      if (below)
        return std::max({regular.ready.largest_below(below),
                         regular.retired.largest_below(below),
                         runs.largest_below(below)});
      auto n = std::max(
          {regular.ready.largest(), regular.retired.largest(), runs.largest()});
      if (whole)
        n = std::max({n, whole->ready.largest(), whole->retired.largest()});
      return n;
    }

    template <class Tree>
    static Block* fit(std::size_t bytes, const Tree& index, const Tree* other) {
      auto* b = index.fit(bytes);
      if (other && (!b || b->size != bytes)) {
        auto* alt = other->fit(bytes);
        if (alt && (!b || alt->size < b->size)) return alt;
      }
      return b;
    }

    Block* ready_fit(std::size_t bytes) const {
      return fit(bytes, regular.ready,
                 whole && bytes >= whole->boundary ? &whole->ready : nullptr);
    }

    Block* available(std::size_t bytes, Stream stream, bool prefer_handoff,
                     bool capture = false) {
      auto* extra = whole && bytes >= whole->boundary ? whole.get() : nullptr;
      auto it = lanes.find(stream);
      if (it != lanes.end()) {
        auto& lane = it->second;
        auto* b = fit(bytes, lane.idle, extra ? &lane.whole : nullptr);
        if (b && (!capture || b->readers.empty())) return b;
      }
      // Capture may only consume reader-free blocks on the warmed lane.
      if (capture) return nullptr;
      if (!prefer_handoff)
        if (auto* b = ready_fit(bytes)) return b;
      auto* b =
          keep_local
              ? fit(bytes, regular.movable, extra ? &extra->movable : nullptr)
              : fit(bytes, regular.retired, extra ? &extra->retired : nullptr);
      if (b) return b;
      if (prefer_handoff)
        if (auto* free = ready_fit(bytes)) return free;
      // Only eligible single blocks can prevent a cross-stream claim.
      if (keep_local && (regular.retired.largest() >= bytes ||
                         (extra && extra->retired.largest() >= bytes)))
        return nullptr;
      return runs.fit(bytes);
    }

    bool separate(const Block& b) const {
      return whole && b.size >= whole->boundary && !b.before && !b.after;
    }
    // LocalFirst reserves one block per size across both trees.
    Block* peer(Block& b) const {
      if (b.local.prev) return b.local.prev;
      if (b.local.next) return b.local.next;
      if (!whole || b.size < whole->boundary) return nullptr;
      auto& other = separate(b) ? b.lane->idle : b.lane->whole;
      auto* p = other.fit(b.size);
      return p && p->size == b.size ? p : nullptr;
    }

    void index(Block& b) noexcept {
      assert(!b.indexed);
      const bool large = separate(b);
      auto& indexes = large ? *whole : regular;
      if (b.lane) {
        (large ? b.lane->whole : b.lane->idle).insert(&b);
        indexes.retired.insert(&b);
        pending_bytes += b.size;
        if (keep_local && peer(b)) {
          b.migratable = true;
          indexes.movable.insert(&b);
        }
      } else {
        indexes.ready.insert(&b);
        ready_bytes += b.size;
      }
      b.indexed = true;
    }

    void unindex(Block& b) noexcept {
      assert(b.indexed);
      const bool large = separate(b);
      auto& indexes = large ? *whole : regular;
      if (b.lane) {
        if (keep_local) {
          if (auto* p = b.migratable ? &b : peer(b)) {
            (separate(*p) ? *whole : regular).movable.remove(p);
            p->migratable = false;
          }
        }
        (large ? b.lane->whole : b.lane->idle).remove(&b);
        indexes.retired.remove(&b);
        pending_bytes -= b.size;
      } else {
        indexes.ready.remove(&b);
        ready_bytes -= b.size;
      }
      b.indexed = false;
    }

    // Runs are maximal physically contiguous free intervals, independent
    // of stream order. Singletons are already covered by ready/retired.
    // The first end above an interior address gives the containing run.
    // No relabeling of interior nodes is needed when a run splits.
    static bool idle(Block* b) { return b && b->indexed; }
    std::size_t position(const Block* b) const {
      // A single arena has compact offsets. OnDemand indexes disjoint
      // SDK segments by address without subtracting unrelated pointers.
      return base ? static_cast<std::size_t>(b->ptr - base)
                  : reinterpret_cast<std::uintptr_t>(b->ptr);
    }
    Block* head(Block* b) const {
      if (!idle(b->before)) return b;
      auto* first = ends.fit(position(b) + 1);
      assert(first && first->ptr <= b->ptr);
      return first;
    }
    void erase_run(Block* first) {
      if (!first->tail) return;
      runs.remove(first);
      ends.remove(first);
      first->tail = nullptr;
    }
    void add_run(Block* first, Block* last) {
      if (first == last) return;
      first->tail = last;
      first->length =
          static_cast<std::size_t>(last->ptr - first->ptr) + last->size;
      first->end = position(first) + first->length;
      runs.insert(first);
      ends.insert(first);
    }
    void connect(Block& b) {
      Block *first = &b, *last = &b;
      if (idle(b.before)) {
        first = head(b.before);
        erase_run(first);
      }
      if (idle(b.after)) {
        last = b.after->tail ? b.after->tail : b.after;
        erase_run(b.after);
      }
      add_run(first, last);
    }
    void disconnect(Block* first, Block* last) {
      auto* left = head(first);
      auto* right = left->tail ? left->tail : left;
      erase_run(left);
      if (left != first) add_run(left, first->before);
      if (right != last) add_run(last->after, right);
    }
  };

  Region small, general;
  Blocks blocks;
  bool dirty = false;

  // The caller holds the cache mutex. Detached claims and trim batches
  // have already been subtracted, even while waiting outside the lock.
  void snapshot_space(MemoryPoolStats& out) const noexcept {
    out.ready_bytes = small.ready_bytes + general.ready_bytes;
    out.pending_bytes = small.pending_bytes + general.pending_bytes;
    out.free_bytes = out.ready_bytes + out.pending_bytes;
  }

  static Lane* retain(Region& region, Stream stream) {
    auto& lane =
        region.lanes.try_emplace(stream, region.regular.ready.key_limit())
            .first->second;
    ++lane.owners;
    return &lane;
  }
  static void drop(Block& b) noexcept {
    if (b.lane && !--b.lane->owners) b.region.lanes.erase(b.primary);
    b.lane = nullptr;
  }
  static void unlink(Block& b) noexcept {
    b.region.disconnect(&b, &b);
    b.region.unindex(b);
  }
  static bool compatible(const Block& b, Block* other) noexcept {
    return Region::idle(other) && b.lane == other->lane && b.readers.empty() &&
           other->readers.empty();
  }
  void merge(Block& left, Block& right) noexcept {
    left.size += right.size;
    left.after = right.after;
    if (left.after) left.after->before = &left;
    drop(right);
    auto& spare = right.region.spare;
    if (spare.empty()) {
      assert(!right.live && !right.indexed && !right.handoffs &&
             !right.segment.address && !right.tail);
      right.readers.clear();
      spare = blocks.extract(right.ptr);
    } else {
      blocks.erase(right.ptr);
    }
  }

  // The cache mutex covers both the region and the address index. Merged
  // nodes no longer belong to a lane, run, handoff or dependency list.
  Block* new_edge(std::byte* ptr, std::size_t bytes, Region& region) {
    auto& spare = region.spare;
    if (spare.empty())
      return &blocks.try_emplace(ptr, ptr, bytes, region).first->second;
    auto& edge = spare.mapped();
    spare.key() = edge.ptr = ptr;
    edge.size = bytes;
    edge.primary = {};
    edge.next = nullptr;
    return &blocks.insert(std::move(spare)).position->second;
  }
  Block& coalesce(Block& b) noexcept {
    Block* span = &b;
    if (compatible(b, b.after)) {
      unlink(*b.after);
      merge(b, *b.after);
    }
    if (compatible(b, b.before)) {
      span = b.before;
      unlink(*span);
      merge(*span, b);
    }
    return *span;
  }
  Block& publish(Block& b, bool new_work = true) noexcept {
    auto* span = &coalesce(b);
    if (new_work && span->lane) dirty = true;
    span->region.connect(*span);
    span->region.index(*span);
    return *span;
  }

  // During retirement, detach the entire selection before publishing any
  // block. Coalescing can erase neighboring entries from the address index.
  template <class Select>
  Block* detach_idle(Select select) noexcept {
    Block* head = nullptr;
    for (auto& entry : blocks) {
      auto& b = entry.second;
      if (!b.indexed || !select(b)) continue;
      unlink(b);
      b.next = head;
      head = &b;
    }
    return head;
  }

  // Preserve the old dependencies on rollback. Retrying the saved fences
  // is enough unless another release or checkout has made the pool dirty.
  void restore_idle(Block* head, bool completed) noexcept {
    while (head) {
      auto& b = *head;
      head = std::exchange(b.next, nullptr);
      if (completed) {
        drop(b);
        b.readers.clear();
        b.primary = {};
      }
      publish(b, false);
    }
  }

  struct Claim {
    Block *first, *last;
    bool wait;

    static bool needs_wait(const Block& b, Stream target) {
      return b.lane && (b.primary != target || !b.readers.empty());
    }
    // Only internal links are stable with the cache mutex released.
    template <class Join, class Order>
    void order(Stream target, Join join, Order order_sources) const {
      if (first == last) {
        join(*first, target);
        return;
      }
      // All fragments are detached. One event per distinct stream fences
      // every earlier use, including when a reader is also a producer.
      std::unordered_set<Stream> sources;
      for (auto* b = first;; b = b->after) {
        if (b->lane) sources.insert(b->primary);
        sources.insert(b->readers.begin(), b->readers.end());
        if (b == last) break;
      }
      sources.erase(target);
      order_sources(sources);
    }
  };

  // A one-piece hit takes a bounded number of word-width index operations.
  // The fallback visits only the k selected fragments, never other runs.
  static Claim claim(Block& candidate, std::size_t bytes, bool high,
                     Stream stream) {
    auto* first = &candidate;
    auto* last = first;
    if (candidate.size < bytes) {
      assert(candidate.tail && candidate.length >= bytes);
      if (high) {
        first = last = candidate.tail;
        for (auto n = last->size; n < bytes; n += first->size)
          first = first->before;
      } else {
        for (auto n = first->size; n < bytes; n += last->size)
          last = last->after;
      }
    }
    auto& region = candidate.region;
    region.disconnect(first, last);
    bool wait = false;
    for (auto* b = first;; b = b->after) {
      region.unindex(*b);
      wait |= Claim::needs_wait(*b, stream);
      if (b == last) break;
    }
    return {first, last, wait};
  }

  void rollback(Claim claim) noexcept {
    for (auto* b = claim.first;;) {
      const bool done = b == claim.last;
      auto* next = b->after;
      publish(*b);
      if (done) return;
      b = next;
    }
  }

  // Prefer distinct device pages for consecutive large tensors without
  // rounding up their sizes. Only split a single ready range. A reusable
  // prefix stays in the free index, and rollback rejoins it on failure.
  void align_front(Claim& selected, std::size_t bytes, std::size_t page) {
    auto* b = selected.first;
    if (bytes < page / 2 || b != selected.last || b->lane || !b->before ||
        b->before->parked || !b->before->live)
      return;
    const auto skip = (-reinterpret_cast<std::uintptr_t>(b->ptr)) & (page - 1);
    if (!skip || skip > bytes || skip > b->size - bytes) return;
    auto* addr = b->ptr + skip;
    auto* right = new_edge(addr, b->size - skip, b->region);
    right->after = b->after;
    if (right->after) right->after->before = right;
    right->before = b;
    b->after = right;
    b->size = skip;
    selected.first = selected.last = right;
    publish(*b);
  }

  // Commit only after all joins. Allocate both metadata objects before
  // changing links. The unconsumed edge keeps its complete old history,
  // including a ready (unowned) remainder or any outstanding readers.
  Block& commit(Claim claim, std::size_t bytes, bool high, Stream stream) {
    auto *first = claim.first, *last = claim.last;
    auto extra =
        static_cast<std::size_t>(last->ptr - first->ptr) + last->size - bytes;
    if (!extra && first == last && first->lane && first->primary == stream) {
      first->readers.clear();
      return *first;
    }
    auto& region = first->region;
    // Splitting on the producer's own stream needs a second reference
    // to the existing lane, with no new hash lookup or lane construction.
    auto* dest =
        first->lane && first->primary == stream ? first->lane : nullptr;
    if (dest)
      ++dest->owners;
    else
      dest = retain(region, stream);
    if (extra) {
      auto* edge = high ? first : last;
      auto offset = high ? extra : edge->size - extra;
      auto* address = edge->ptr + offset;
      Block* right;
      try {
        right = new_edge(address, edge->size - offset, region);
      } catch (...) {
        if (!--dest->owners) region.lanes.erase(stream);
        throw;
      }
      right->after = edge->after;
      if (right->after) right->after->before = right;
      right->before = edge;
      edge->after = right;
      edge->size = offset;
      if (high) {
        first = right;
        publish(*edge);
      } else {
        right->primary = edge->primary;
        right->lane = std::exchange(edge->lane, nullptr);
        right->readers = std::move(edge->readers);
        publish(*right);
      }
    }
    while (first->size < bytes) merge(*first, *first->after);
    drop(*first);
    first->lane = dest;
    first->primary = stream;
    first->readers.clear();
    return *first;
  }
};

// Bound to the stable address of one MemoryClient state. The manager keeps
// pool alive until all callbacks and any residual raw leases have retired.
struct RawPoolClient {
  MultiStreamMemoryPool* pool = nullptr;
  PoolSpace::Allocation* head = nullptr;
  // When there is no private quota, update counters in the same critical
  // section as the block instead of taking a second client lock.
  MemoryClientStats* inline_stats = nullptr;
  std::mutex* account_mutex = nullptr;
  std::mutex& mutex() const;
  const std::atomic<bool>* parallel_mode() const;
  RawPoolClient() = default;
  RawPoolClient(const RawPoolClient&) = delete;
  ~RawPoolClient();
  std::byte* allocate(std::size_t, runtime::Stream, AllocationLifetime);
  std::size_t release(void*);
};
}  // namespace infini::rt::detail
