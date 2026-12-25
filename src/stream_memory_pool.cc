#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/stream_memory_pool.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "capture_scope.h"
#include "device_scope.h"
#include "event_ops.h"
#include "extension_capabilities.h"
#include "free_extents.h"
#include "memory_policy.h"
#include "reclamation.h"
#include "segment_provider.h"
#include "stream_dependency.h"

namespace infini::rt {
namespace {
void warn(runtime::Error status, const char* operation) noexcept {
  if (status != runtime::kSuccess)
    std::fprintf(stderr, "StreamMemoryPool cleanup %s error=%lld\n", operation,
                 static_cast<long long>(status));
}
}  // namespace

struct StreamMemoryPool::State : detail::ReclaimNode,
                                 std::enable_shared_from_this<State> {
  struct Block {
    void* ptr = nullptr;
    detail::NativeSegment segment;
    std::size_t size = 0;
    detail::ExtentLink<Block> link;
    // Links never cross a native allocation. Only an unsplit root is
    // eligible for eviction, and no interior pointer reaches the SDK.
    Block *before = nullptr, *after = nullptr;
    bool whole() const { return !before && !after; }
    bool exact = false;
    std::size_t pin_count = 0;
    bool in_use = false;
    std::size_t use_count = 0;
    uint64_t generation = 0;
    uint64_t allocation_capture_generation = 0;
  };
  // The nested Direct allocator borrows stream_. Retire its allocation and
  // the stream owner together, even if another queue drops the last lease.
  struct DirectBlock : Block, detail::ReclaimNode {
    std::shared_ptr<State> owner;
    std::shared_ptr<std::byte> allocation;  // Destroy before owner.

    static void dispose(DirectBlock* block) noexcept {
      block->destroy = [](detail::ReclaimNode* node) noexcept {
        delete static_cast<DirectBlock*>(node);
      };
      if (block->owner && detail::Reclaimer::Scope::defer(
                              block, block->owner->device_, block->size))
        return;
      delete block;
    }
  };
  // Return to either index needs no host allocation, even on rollback.
  using Idle = detail::FreeExtents<Block, &Block::link>;
  Idle cached_{SIZE_MAX}, exact_{SIZE_MAX}, frozen_{SIZE_MAX};
  std::unique_ptr<MultiStreamMemoryPool> arena_;
  Device device_;
  runtime::GraphContext context_;
  runtime::Stream stream_ = nullptr;
  std::optional<detail::SegmentProvider> segments_;
  bool order_consumers_ = false;
  bool query_stream_ = false;
  bool query_capture_ = false;
  bool pinned_mode_ = false;
  bool recovering_ = false;
  std::thread::id pin_owner_;
  uint64_t capture_generation_ = 0;
  std::unordered_map<void*, std::shared_ptr<Block>> all_blocks_;
  // Reuse one map node and its control block on the common sequential
  // Single-stream path. The slice itself is immediately returned to the Arena.
  decltype(all_blocks_)::node_type spare_;
  std::vector<std::shared_ptr<Block>> capture_frozen_blocks_;
  std::unordered_set<Block*> capture_frozen_block_set_;
  std::mutex mutex_;

  detail::PoolLayout layout_;
  std::unique_ptr<MultiStreamMemoryPool> direct_;
  State(Device device, std::optional<std::size_t> alignment,
        MemoryPoolPolicy policy, bool implicit = false)
      : device_(device),
        layout_(device,
                alignment.value_or(detail::PoolLayout::default_alignment)) {
    if (device_.type() == Device::Type::kCount)
      throw std::invalid_argument("invalid pool device type");
    detail::DeviceScope guard{device_.type(), device_.index(), true};
    runtime::ExtensionCapabilities caps;
    try {
      detail::Check(runtime::StreamCreate(&stream_), "create pool stream");
      caps = runtime::GetExtensionCapabilities();
      detail::RequirePoolIdentity(device_.type(), policy);
      context_ = caps.stream_context ? runtime::PoolContext(stream_)
                                     : runtime::AllocationContext(device_);
      if (caps.stream_context || caps.current_context)
        detail::Check(static_cast<runtime::Error>(context_.native_status),
                      "cannot identify pool stream context");
      if (policy == MemoryPoolPolicy::Arena) {
        if ((caps.stream_context || caps.current_context) &&
            (!context_.valid() || !context_.context))
          throw std::runtime_error("cannot identify pool context");
        arena_ = MultiStreamMemoryPool::stream_client_(
            device_, context_.context, stream_, alignment, implicit);
        if (arena_)
          layout_ = detail::PoolLayout(device_, arena_->alignment_bytes());
      } else if (policy == MemoryPoolPolicy::Direct) {
        MemoryPoolOptions options{MemoryPoolPolicy::Direct};
        options.alignment_bytes = alignment;
        direct_ = std::make_unique<MultiStreamMemoryPool>(device_, options);
        layout_ = detail::PoolLayout(device_, direct_->alignment_bytes());
      } else if (policy != MemoryPoolPolicy::OnDemand) {
        throw std::invalid_argument("invalid stream pool policy");
      }
      if (!arena_ && !direct_)
        segments_.emplace(device_, stream_, caps.async_allocation,
                          caps.last_error);
    } catch (...) {
      if (stream_)
        warn(runtime::StreamDestroy(stream_), "partial stream destroy");
      throw;
    }
    query_capture_ = caps.capture_query;
    query_stream_ = caps.stream_query;
    order_consumers_ = device_.type() != Device::Type::kCpu;
  }

  void check_growth_() {
    if (device_.type() != Device::Type::kCpu &&
        detail::managed_capture_active())
      throw std::runtime_error("pool cannot grow during managed capture");
    if (query_capture_) {
      runtime::CaptureState status;
      detail::Check(runtime::StreamGetCaptureState(stream_, &status),
                    "query pool stream capture");
      if (status != runtime::CaptureState::Detached)
        throw std::runtime_error(
            "pool cannot grow during capture; preallocate blocks before "
            "capture");
    }
  }
  std::byte* borrow_(std::size_t size, bool allow_retry) {
    bool capture = detail::managed_capture_active();
    if (query_capture_ && !capture) {
      runtime::CaptureState status;
      detail::Check(runtime::StreamGetCaptureState(stream_, &status),
                    "query pool stream capture");
      capture = status != runtime::CaptureState::Detached;
    }
    try {
      return arena_->borrow_(size, stream_, capture);
    } catch (const std::bad_alloc&) {
      if (allow_retry && !capture) throw detail::Exhausted{};
      throw;
    }
  }

  void freeze_for_capture_(const std::shared_ptr<Block>& block) {
    if (pinned_mode_ && pin_owner_ == std::this_thread::get_id() &&
        !capture_frozen_block_set_.count(block.get())) {
      capture_frozen_blocks_.push_back(block);
      try {
        capture_frozen_block_set_.insert(block.get());
      } catch (...) {
        capture_frozen_blocks_.pop_back();
        throw;
      }
      if (!block->in_use && !block->pin_count && !block->exact) {
        cached_.remove(block.get());
        frozen_.insert(block.get());
      }
      ++block->pin_count;
    }
  }
  void release_frozen_blocks_(
      const std::vector<std::shared_ptr<Block>>& blocks) noexcept {
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      for (const auto& block : blocks) unpin_(*block);
    } catch (...) {
    }
  }
  Idle& idle_(const Block& b) {
    return b.exact ? exact_ : b.pin_count ? frozen_ : cached_;
  }

  void merge_(Block& left, Block& right) noexcept {
    left.size += right.size;
    left.after = right.after;
    if (left.after) left.after->before = &left;
    all_blocks_.erase(right.ptr);
  }

  // The two adjacent idle ranges are already maximal. Pinned boundaries
  // stay intact until the last lease releases the address.
  void recycle_(Block& b) noexcept {
    if (direct_ && !b.pin_count) {
      // Take the reference only as the block leaves the owning index.
      static_cast<DirectBlock&>(b).owner = shared_from_this();
      all_blocks_.erase(b.ptr);
      return;
    }
    if (arena_ && !b.pin_count) {
      auto* ptr = b.ptr;
      if (spare_.empty())
        spare_ = all_blocks_.extract(ptr);
      else
        all_blocks_.erase(ptr);
      arena_->return_slice_(ptr);
      return;
    }
    auto* span = &b;
    auto available = [](Block* p) { return p && !p->in_use && !p->pin_count; };
    if (!b.pin_count) {
      if (available(b.after)) {
        cached_.remove(b.after);
        merge_(b, *b.after);
      }
      if (available(b.before)) {
        span = b.before;
        cached_.remove(span);
        merge_(*span, b);
      }
    }
    idle_(*span).insert(span);
  }

  void unpin_(Block& b) noexcept {
    if (b.pin_count == 1 && !b.in_use) {
      idle_(b).remove(&b);
      --b.pin_count;
      recycle_(b);
    } else {
      --b.pin_count;
    }
  }

  // Allocate all metadata before changing the old extent. Keep the tail
  // reusable even during capture, without an SDK allocation.
  void split_(Block& b, std::size_t size) {
    if (b.size == size) return;
    auto tail = std::make_shared<Block>();
    tail->ptr = static_cast<std::byte*>(b.ptr) + size;
    tail->size = b.size - size;
    all_blocks_.emplace(tail->ptr, tail);
    tail->before = &b;
    tail->after = b.after;
    if (tail->after) tail->after->before = tail.get();
    b.size = size;
    b.after = tail.get();
    cached_.insert(tail.get());
  }

  std::byte* allocate_impl_(std::size_t requested, bool exact) {
    auto size = requested;
    if (size == 0) {
      if (exact)
        throw std::invalid_argument("exact allocator request must be nonzero");
      return nullptr;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    size = layout_.rounded(size);
    const uint64_t generation =
        pinned_mode_ && pin_owner_ == std::this_thread::get_id()
            ? capture_generation_
            : 0;
    // A graph owns its exact address range. Reuse an identical range on
    // this stream, but never split it while the graph can still replay.
    auto* hit = (exact ? exact_ : frozen_).fit(size);
    if (hit && hit->size != size) hit = nullptr;
    if (!hit && !exact) hit = cached_.fit(size);
    if (hit) {
      auto block = all_blocks_.at(hit->ptr);
      idle_(*hit).remove(hit);
      hit->in_use = true;
      try {
        split_(*hit, size);
        freeze_for_capture_(block);
      } catch (...) {
        hit->in_use = false;
        recycle_(*hit);
        throw;
      }
      ++hit->generation;
      hit->allocation_capture_generation = generation;
      hit->use_count = 1;
      return static_cast<std::byte*>(hit->ptr);
    }

    const bool allow_retry = !pinned_mode_ && !recovering_;
    decltype(all_blocks_)::node_type node;
    if (!spare_.empty() && spare_.mapped().use_count() == 1)
      node = std::move(spare_);
    std::shared_ptr<Block> block;
    if (direct_)
      block =
          std::shared_ptr<DirectBlock>(new DirectBlock, DirectBlock::dispose);
    else
      block = node.empty() ? std::make_shared<Block>() : node.mapped();
    block->ptr = nullptr;
    block->size = size;
    block->exact = exact;
    block->in_use = true;
    block->use_count = 1;
    block->allocation_capture_generation = generation;
    // Capacity belongs to a backing segment, never to the smaller user
    // allocation. Unrelated live weights do not prevent replacement.
    std::shared_ptr<Block> replace;
    if (!arena_ && !exact && allow_retry && cached_.largest()) {
      auto* previous = cached_.fit(cached_.largest());
      if (previous->whole()) replace = all_blocks_.at(previous->ptr);
    }
    auto epoch = replace ? replace->generation : 0;
    auto previous = replace ? replace->size : 0;
    lock.unlock();
    if (replace) {
      check_growth_();
      evict_(replace, epoch);
      block->size = detail::PlanGrowth(device_, size, previous, layout_).bytes;
    }
    try {
      if (direct_) {
        check_growth_();
        auto& direct = static_cast<DirectBlock&>(*block);
        direct.allocation = direct_->allocate_shared(size, stream_);
        block->ptr = direct.allocation.get();
      } else if (arena_) {
        block->ptr = borrow_(requested, allow_retry);
      } else {
        if (!replace) check_growth_();
        block->ptr = segments_->allocate(block->segment, block->size, layout_,
                                         allow_retry);
      }
      lock.lock();
      if (node.empty()) {
        all_blocks_.emplace(block->ptr, block);
      } else {
        node.key() = block->ptr;
        all_blocks_.insert(std::move(node));
      }
      split_(*block, size);
      freeze_for_capture_(block);
    } catch (...) {
      if (!lock.owns_lock()) lock.lock();
      if (block->ptr || block->segment.address) {
        if (block->after) {
          cached_.remove(block->after);
          merge_(*block, *block->after);
        }
        all_blocks_.erase(block->ptr);
        lock.unlock();
        if (arena_)
          arena_->return_slice_(block->ptr);
        else if (segments_)
          segments_->release(block->segment);
      }
      throw;
    }
    return static_cast<std::byte*>(block->ptr);
  }
  void evict_(const std::shared_ptr<Block>& block, uint64_t epoch,
              bool fenced = false) {
    std::optional<detail::PhysicalPhase> phase;
    if (!fenced && !segments_->asynchronous() &&
        device_.type() != Device::Type::kCpu) {
      phase.emplace();
      if (order_consumers_)
        detail::Check(runtime::StreamSynchronize(stream_),
                      "wait before pool free");
    }
    segments_->check_before_release();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = all_blocks_.find(block->ptr);
      if (it == all_blocks_.end() || it->second != block ||
          block->generation != epoch || block->pin_count || block->in_use ||
          !block->whole())
        return;
      idle_(*block).remove(block.get());
      all_blocks_.erase(it);
    }
    auto status = segments_->release(block->segment);
    if (!fenced) detail::Check(status, "replace idle pool segment");
  }

  void deallocate(std::byte* ptr) {
    if (!ptr) return;
    std::unique_lock<std::mutex> lock(mutex_);
    auto it = all_blocks_.find(reinterpret_cast<void*>(ptr));
    if (it == all_blocks_.end())
      throw std::runtime_error("Pointer not allocated by this allocator");
    auto block = it->second;
    if (!block->in_use || block->use_count == 0)
      throw std::runtime_error("Double free detected in StreamMemoryPool");
    if (block->use_count > 1) {
      --block->use_count;
      return;
    }
    block->use_count = 0;
    block->in_use = false;
    recycle_(*block);
    lock.unlock();  // A Direct owner may submit SDK cleanup.
  }
  std::size_t retain_allocation(void* ptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = all_blocks_.find(ptr);
    if (it == all_blocks_.end())
      throw std::runtime_error("Pointer not allocated by this allocator");
    auto block = it->second;
    if (!block->in_use) idle_(*block).remove(block.get());
    block->in_use = true;
    ++block->generation;
    ++block->use_count;
    return block->size;
  }
  // Only the last owner calls this. Count physical allocations once,
  // including unused bins, oversized blocks and pinned allocations.
  std::size_t retained_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const auto& entry : all_blocks_)
      bytes += (arena_ || direct_) ? entry.second->size
                                   : entry.second->segment.bytes;
    return bytes;
  }
  // Pin leases and the pool share this deleter. Only the last reference
  // transfers ownership, without allocating on the observation path.
  static void dispose(State* state) noexcept {
    state->destroy = [](detail::ReclaimNode* node) noexcept {
      delete static_cast<State*>(node);
    };
    if (!detail::Reclaimer::Scope::defer(state, state->device_,
                                         state->retained_bytes()))
      delete state;
  }
  ~State() noexcept {
    // Publish even abandoned raw slices with their stream dependency.
    // The arena owns the retryable stream fence independently of this client.
    if (arena_) {
      for (auto& entry : all_blocks_) arena_->return_slice_(entry.first);
      arena_->close_client_();
      return;
    }
    // The final shared owner, not the user-facing pool object, closes the
    // queue. Never free backing storage if completion cannot be established.
    std::optional<detail::PhysicalPhase> phase;
    if (device_.type() != Device::Type::kCpu) phase.emplace();
    try {
      detail::PoolCleanupScope guard(device_, context_);
      if (direct_) {
        capture_frozen_blocks_.clear();
        all_blocks_.clear();
        direct_->trim();
        direct_.reset();
      }
      if (stream_) {
        const auto status = runtime::StreamSynchronize(stream_);
        if (status != runtime::kSuccess) {
          detail::PhysicalPhase::report(status, retained_bytes());
          warn(status, "drain before release; resources retained");
          return;
        }
      }
      for (auto& entry : all_blocks_) {
        auto& root = *entry.second;
        if (root.before) continue;
        segments_->release(root.segment);
      }
      const auto diagnostics =
          segments_ ? segments_->diagnostics() : PoolFreeDiagnostics{};
      if (diagnostics.ambiguous_blocks)
        std::fprintf(stderr,
                     "StreamMemoryPool uncertain free outcome for %zu "
                     "blocks (%zu bytes), last error=%lld\n",
                     diagnostics.ambiguous_blocks, diagnostics.ambiguous_bytes,
                     static_cast<long long>(diagnostics.last_error));
      if (stream_) {
        const auto status = runtime::StreamSynchronize(stream_);
        if (status != runtime::kSuccess) {
          detail::PhysicalPhase::report(status, 0);
          warn(status, "complete frees; stream retained");
          return;
        }
        const auto close = runtime::StreamDestroy(stream_);
        if (close != runtime::kSuccess) detail::PhysicalPhase::report(close, 0);
        warn(close, "destroy stream");
        stream_ = nullptr;
      }
    } catch (const std::exception& error) {
      detail::PhysicalPhase::report(static_cast<runtime::Error>(1),
                                    retained_bytes());
      std::fprintf(stderr, "StreamMemoryPool cleanup resources retained: %s\n",
                   error.what());
    } catch (...) {
      detail::PhysicalPhase::report(static_cast<runtime::Error>(1),
                                    retained_bytes());
      std::fprintf(
          stderr,
          "StreamMemoryPool cleanup resources retained: unknown error\n");
    }
  }
};

struct StreamMemoryPool::PinState {
  std::shared_ptr<State> owner;
  std::vector<std::shared_ptr<State::Block>> blocks;
  PinState(std::shared_ptr<State> state,
           std::vector<std::shared_ptr<State::Block>> retained) noexcept
      : owner(std::move(state)), blocks(std::move(retained)) {}
  ~PinState() noexcept { owner->release_frozen_blocks_(blocks); }
};
StreamMemoryPool::PinLease::PinLease(std::shared_ptr<PinState> state) noexcept
    : state_(std::move(state)) {}
StreamMemoryPool::PinLease::~PinLease() noexcept = default;
StreamMemoryPool::StreamMemoryPool(Device device)
    : state_(
          new State(device, std::nullopt,
                    detail::DefaultMemoryOptions(device.type()).policy, true),
          State::dispose) {}
StreamMemoryPool::StreamMemoryPool(Device device, MemoryPoolPolicy policy)
    : state_(new State(device, std::nullopt, policy), State::dispose) {}
StreamMemoryPool::StreamMemoryPool(Device device, Alignment alignment)
    : state_(
          new State(device, alignment.bytes,
                    detail::DefaultMemoryOptions(device.type()).policy, true),
          State::dispose) {}
StreamMemoryPool::~StreamMemoryPool() noexcept = default;
Device StreamMemoryPool::device() const { return state_->device_; }
runtime::Stream StreamMemoryPool::stream() const { return state_->stream_; }
runtime::Stream StreamMemoryPool::allocation_stream() const noexcept {
  return state_->stream_;
}

struct StreamMemoryPool::Lease {
  std::shared_ptr<State> state;
  void* base;
  std::size_t bytes;
  void operator()(void* p) noexcept {
    state->deallocate(static_cast<std::byte*>(p));
    state.reset();
  }
};

bool Storage::check_single_stream(runtime::Stream stream) const {
  auto* lease = std::get_deleter<StreamMemoryPool::Lease>(owner_);
  if (!lease) return false;
  auto& pool = *lease->state;
  const auto start = reinterpret_cast<std::uintptr_t>(lease->base);
  const auto p = reinterpret_cast<std::uintptr_t>(data());
  if (device_ != pool.device_ || p < start || p - start > lease->bytes ||
      bytes_ > lease->bytes - (p - start))
    throw std::invalid_argument("storage outside single-stream allocation");
  if (stream != pool.stream_)
    throw std::invalid_argument("StreamMemoryPool requires its own stream");
  detail::DeviceScope guard(device_.type(), device_.index(), true);
  pool.check_growth_();  // Same eager-only contract as other managed handoffs.
  return true;
}

Storage StreamMemoryPool::allocate(Device d, std::size_t bytes) {
  if (d != device()) throw std::invalid_argument("allocator device mismatch");
  auto* ptr = allocate(bytes);
  // A zero-byte allocation still needs a live control block. Constructing
  // shared_ptr also invokes the deleter if control block allocation fails.
  std::shared_ptr<void> owner(ptr, Lease{state_, ptr, bytes});
  auto kind =
      d.type() == Device::Type::kCpu ? MemoryKind::Host : MemoryKind::Device;
  return Storage::import(d, ptr, bytes, std::move(owner), kind);
}

std::size_t StreamMemoryPool::alignment_bytes() const noexcept {
  return state_->layout_.alignment;
}
std::byte* StreamMemoryPool::allocate(std::size_t size) {
  return allocate_on_stream(size, stream());
}
std::byte* StreamMemoryPool::allocate_exact(std::size_t size) {
  return allocate_with_retry_(size, stream(), {}, true);
}
std::byte* StreamMemoryPool::allocate_on_stream(std::size_t size,
                                                runtime::Stream consumer) {
  return allocate_on_stream(size, consumer, {});
}
std::byte* StreamMemoryPool::allocate_on_stream(
    std::size_t size, runtime::Stream consumer,
    const MemoryPressureHandler& reclaim) {
  return allocate_with_retry_(size, consumer, reclaim, false);
}

std::byte* StreamMemoryPool::allocate_with_retry_(
    std::size_t size, runtime::Stream consumer,
    const MemoryPressureHandler& reclaim, bool exact) {
  detail::DeviceScope guard(device().type(), device().index(), true);
  auto check_detached = [&] {
    if (device().type() != Device::Type::kCpu &&
        detail::managed_capture_active())
      throw std::logic_error("consumer allocation during managed capture");
    if (!state_->query_capture_) return;
    for (auto s : {stream(), consumer}) {
      if (!s) continue;
      runtime::CaptureState capture;
      detail::Check(runtime::StreamGetCaptureState(s, &capture),
                    "query capture");
      if (capture != runtime::CaptureState::Detached)
        throw std::logic_error("consumer allocation during capture");
    }
  };
  if (consumer != stream()) check_detached();
  std::byte* ptr = nullptr;
  try {
    ptr = state_->allocate_impl_(size, exact);
  } catch (const detail::Exhausted&) {
    {
      std::lock_guard<std::mutex> lock(state_->mutex_);
      if (state_->recovering_ || state_->pinned_mode_) throw;
      state_->recovering_ = true;
    }
    struct Reset {
      State& state;
      ~Reset() {
        std::lock_guard<std::mutex> lock(state.mutex_);
        state.recovering_ = false;
      }
    } reset{*state_};
    check_detached();
    if (reclaim) {
      detail::DeviceScope callback(device().type(), device().index(), true);
      reclaim();
    }
    // Re-select the pool device before retrying and before bridging streams.
    detail::DeviceScope restore(device().type(), device().index(), true);
    check_detached();
    trim();
    ptr = state_->allocate_impl_(size, exact);
  }
  if (ptr && state_->order_consumers_ && consumer != stream()) {
    try {
      detail::DeviceScope bridge(device().type(), device().index(), true);
      detail::OrderAfter(consumer, stream(), state_->query_stream_);
    } catch (...) {
      deallocate(ptr);
      throw;
    }
  }
  return ptr;
}

bool StreamMemoryPool::can_reuse_queued(
    std::byte* ptr, runtime::Stream s,
    const runtime::GraphContext& created) const {
  if (!ptr || !s || s != stream() || runtime_device_type() != device().type() ||
      !created.matches(runtime::CurrentGraphContext(s)))
    return false;
  runtime::CaptureState capture;
  if (!state_->query_capture_ ||
      runtime::StreamGetCaptureState(s, &capture) != runtime::kSuccess ||
      capture != runtime::CaptureState::Detached)
    return false;
  std::lock_guard<std::mutex> lock(state_->mutex_);
  auto it = state_->all_blocks_.find(ptr);
  if (state_->pinned_mode_ || state_->recovering_ ||
      it == state_->all_blocks_.end())
    return false;
  const auto& b = *it->second;
  return b.in_use && b.use_count == 1 && !b.pin_count && !b.exact;
}
void StreamMemoryPool::deallocate(std::byte* ptr) { state_->deallocate(ptr); }
std::size_t StreamMemoryPool::retain_allocation(void* ptr) {
  return state_->retain_allocation(ptr);
}
void StreamMemoryPool::begin_pin_mode() {
  std::lock_guard<std::mutex> lock(state_->mutex_);
  if (state_->pinned_mode_ || state_->recovering_)
    throw std::runtime_error("allocator graph capture is already active");
  if (!state_->capture_frozen_blocks_.empty() ||
      !state_->capture_frozen_block_set_.empty())
    throw std::runtime_error("allocator pin transaction contains stale blocks");
  if (state_->capture_generation_ == std::numeric_limits<uint64_t>::max())
    throw std::overflow_error("allocator capture generation exhausted");
  ++state_->capture_generation_;
  state_->pinned_mode_ = true;
  state_->pin_owner_ = std::this_thread::get_id();
}
std::shared_ptr<StreamMemoryPool::PinLease>
StreamMemoryPool::commit_pin_mode() {
  std::vector<std::shared_ptr<State::Block>> blocks;
  {
    std::lock_guard<std::mutex> lock(state_->mutex_);
    if (!state_->pinned_mode_) return nullptr;
    if (state_->pin_owner_ != std::this_thread::get_id())
      throw std::runtime_error(
          "cannot commit allocator pin mode: another thread owns the graph "
          "capture");
    state_->pinned_mode_ = false;
    state_->pin_owner_ = {};
    blocks = std::move(state_->capture_frozen_blocks_);
    state_->capture_frozen_block_set_.clear();
  }
  try {
    auto retained = std::make_shared<PinState>(state_, std::move(blocks));
    return std::shared_ptr<PinLease>(new PinLease(std::move(retained)));
  } catch (...) {
    state_->release_frozen_blocks_(blocks);
    throw;
  }
}
void StreamMemoryPool::cancel_pin_mode() {
  std::vector<std::shared_ptr<State::Block>> retired;
  std::lock_guard<std::mutex> lock(state_->mutex_);
  if (state_->pinned_mode_ && state_->pin_owner_ != std::this_thread::get_id())
    throw std::runtime_error(
        "cannot cancel allocator pin mode: another thread owns the graph "
        "capture");
  for (const auto& block : state_->capture_frozen_blocks_)
    state_->unpin_(*block);
  retired.swap(state_->capture_frozen_blocks_);
  state_->capture_frozen_block_set_.clear();
  state_->pinned_mode_ = false;
  state_->pin_owner_ = {};
}
bool StreamMemoryPool::retain_for_capture(void* ptr) {
  std::lock_guard<std::mutex> lock(state_->mutex_);
  if (!state_->pinned_mode_ || state_->pin_owner_ != std::this_thread::get_id())
    throw std::runtime_error(
        "allocator graph capture is not active on this thread");
  auto it = state_->all_blocks_.find(ptr);
  if (it == state_->all_blocks_.end())
    throw std::runtime_error("capture requires pool-owned memory");
  state_->freeze_for_capture_(it->second);
  return it->second->allocation_capture_generation !=
         state_->capture_generation_;
}
std::size_t StreamMemoryPool::pinned_bytes() {
  std::lock_guard<std::mutex> lock(state_->mutex_);
  std::size_t bytes = 0;
  for (const auto& entry : state_->all_blocks_)
    if (entry.second->pin_count > 0) bytes += entry.second->size;
  return bytes;
}
PoolFreeDiagnostics StreamMemoryPool::free_diagnostics() const {
  if (state_->direct_) return state_->direct_->free_diagnostics();
  return state_->segments_ ? state_->segments_->diagnostics()
                           : PoolFreeDiagnostics{};
}
void StreamMemoryPool::trim() {
  if (state_->direct_) return state_->direct_->trim();
  if (device().type() != Device::Type::kCpu && detail::managed_capture_active())
    throw std::logic_error("pool trim during managed capture");
  detail::DeviceScope guard{state_->device_.type(), state_->device_.index(),
                            true};
  if (state_->query_capture_) {
    runtime::CaptureState capture;
    detail::Check(runtime::StreamGetCaptureState(stream(), &capture),
                  "query capture");
    if (capture != runtime::CaptureState::Detached)
      throw std::logic_error("pool trim during capture");
  }
  if (state_->arena_) return;
  // Snapshot identities, not addresses: another trim may release a block
  // and a cold allocation may already have recycled its address. Never
  // carry an iterator or a metadata lock through SDK admission or calls.
  struct Candidate {
    std::shared_ptr<State::Block> block;
    uint64_t generation;
  };
  std::vector<Candidate> candidates;
  {
    std::lock_guard<std::mutex> lock(state_->mutex_);
    for (const auto& entry : state_->all_blocks_) {
      const auto& b = entry.second;
      if (b->whole() && !b->pin_count && !b->in_use)
        candidates.push_back({b, b->generation});
    }
  }
  std::optional<detail::PhysicalPhase> phase;
  if (!candidates.empty() && !state_->segments_->asynchronous() &&
      device().type() != Device::Type::kCpu)
    phase.emplace();
  // A host Free need not fence device work. Snapshot first and reject
  // blocks checked out again during the wait. A failed fence consumes
  // nothing.
  if (!candidates.empty() && !state_->segments_->asynchronous() &&
      state_->order_consumers_)
    detail::Check(runtime::StreamSynchronize(stream()),
                  "wait before pool free");
  for (const auto& candidate : candidates)
    state_->evict_(candidate.block, candidate.generation, true);
  state_->segments_->check_diagnostics();
}

}  // namespace infini::rt
