#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <algorithm>
#include <atomic>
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
#include "native_memory.h"
#include "reclamation.h"
#include "stream_dependency.h"

namespace infini::rt {
namespace {
void warn(runtime::Error status, const char* operation) noexcept {
  if (status != runtime::kSuccess)
    std::fprintf(stderr, "ReusableMemoryPool cleanup %s error=%lld\n",
                 operation, static_cast<long long>(status));
}
// Optional native policies stay in InfiniRT. Unqualified backends fail closed.
template <class Native, class = void>
struct AllocationPolicy {
  static constexpr bool supported = false;
  runtime::Error pending() const { return runtime::kSuccess; }

  runtime::Error retry(runtime::Error status, std::size_t) const {
    return status;
  }
};

template <class Native>
struct AllocationPolicy<
    Native, std::void_t<decltype(Native::AllocationPendingError()),
                        decltype(Native::AllocationIsOOM(
                            std::declval<typename Native::Error>())),
                        decltype(Native::PrepareAllocationRetry(
                            std::declval<typename Native::Error>()))>> {
  static constexpr bool supported = true;
  runtime::Error pending() const {
    return static_cast<runtime::Error>(Native::AllocationPendingError());
  }

  template <class T>
  static auto retry_native(typename T::Error status, std::size_t requested, int)
      -> decltype(T::PrepareAllocationRetry(status, requested),
                  runtime::Error{}) {
    return static_cast<runtime::Error>(
        T::PrepareAllocationRetry(status, requested));
  }

  template <class T>
  static runtime::Error retry_native(typename T::Error status, std::size_t,
                                     long) {
    return T::AllocationIsOOM(status)
               ? static_cast<runtime::Error>(T::PrepareAllocationRetry(status))
               : static_cast<runtime::Error>(status);
  }

  runtime::Error retry(runtime::Error status, std::size_t requested) const {
    return retry_native<Native>(static_cast<typename Native::Error>(status),
                                requested, 0);
  }
};

template <class Fn, class T>
T allocation_policy(Device::Type device, Fn&& fn, T fallback) {
#define INFINI_RT_ALLOCATION_POLICY_CASE(type) \
  case Device::Type::type:                     \
    return fn(AllocationPolicy<runtime::Runtime<Device::Type::type>>{});
  switch (device) {
#if defined(WITH_CPU)
    INFINI_RT_ALLOCATION_POLICY_CASE(kCpu)
#endif
#if defined(WITH_NVIDIA)
    INFINI_RT_ALLOCATION_POLICY_CASE(kNvidia)
#endif
#if defined(WITH_ASCEND)
    INFINI_RT_ALLOCATION_POLICY_CASE(kAscend)
#endif
#if defined(WITH_CAMBRICON)
    INFINI_RT_ALLOCATION_POLICY_CASE(kCambricon)
#endif
#if defined(WITH_METAX)
    INFINI_RT_ALLOCATION_POLICY_CASE(kMetax)
#endif
#if defined(WITH_HYGON)
    INFINI_RT_ALLOCATION_POLICY_CASE(kHygon)
#endif
    default:
      return fallback;
  }
#undef INFINI_RT_ALLOCATION_POLICY_CASE
}
}  // namespace

bool detail::CanRecoverAllocation(Device::Type type) {
  return allocation_policy(
      type, [](auto policy) { return policy.supported; }, false);
}

struct Exhausted : std::runtime_error {
  Exhausted() : std::runtime_error("arena capacity exhausted") {}
  explicit Exhausted(runtime::Error status)
      : std::runtime_error("pool out of memory, status=" +
                           std::to_string(static_cast<long long>(status))) {}
};

struct ReusableMemoryPool::State : detail::ReclaimNode {
  struct Block {
    std::shared_ptr<std::byte> direct;
    void* ptr = nullptr;
    void* native = nullptr;  // Only the segment root owns an SDK address.
    std::size_t native_bytes = 0;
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
  // Return to either index needs no host allocation, even on rollback.
  using Idle = detail::FreeExtents<Block, &Block::link>;
  Idle cached_{SIZE_MAX}, exact_{SIZE_MAX}, frozen_{SIZE_MAX};
  std::unique_ptr<MultiStreamMemoryPool> arena_;
  Device device_;
  runtime::GraphContext context_;
  runtime::Stream stream_ = nullptr;
  runtime::Stream allocation_stream_ = nullptr;
  bool order_consumers_ = false;
  bool query_stream_ = false;
  bool query_capture_ = false;
  bool query_error_ = false;
  PoolFreeDiagnostics free_diagnostics_;
  bool pinned_mode_ = false;
  bool recovering_ = false;
  std::thread::id pin_owner_;
  uint64_t capture_generation_ = 0;
  std::unordered_map<void*, std::shared_ptr<Block>> all_blocks_;
  std::vector<std::shared_ptr<Block>> capture_frozen_blocks_;
  std::unordered_set<Block*> capture_frozen_block_set_;
  std::mutex mutex_;

  detail::PoolLayout layout_;
  std::unique_ptr<MultiStreamMemoryPool> direct_;
  std::atomic<bool> needs_padding_{false};
  State(Device device, Growth growth, std::optional<std::size_t> alignment,
        MemoryPoolPolicy policy)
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
      // Adaptive pools are reclaimed inside Cache's own context binding.
      // An unknown identity cannot silently opt out of a device reservation.
      if (growth == Growth::PoolStream) {
        if (caps.stream_context)
          context_ = runtime::PoolContext(stream_);
        else if (caps.current_context)
          context_ = runtime::AllocationContext(device_);
        bool identified = (!caps.stream_context && !caps.current_context) ||
                          (context_.valid() && context_.context);
        if (policy == MemoryPoolPolicy::Arena) {
          if (!identified)
            throw std::runtime_error("cannot identify pool context");
          arena_ = MultiStreamMemoryPool::client_(device_, context_.context,
                                                  stream_, alignment);
          if (arena_)
            layout_ = detail::PoolLayout(device_, arena_->alignment_bytes());
        } else if (policy == MemoryPoolPolicy::Direct) {
          MemoryPoolOptions options{MemoryPoolPolicy::Direct};
          options.alignment_bytes = alignment;
          direct_ = std::make_unique<MultiStreamMemoryPool>(device_, options);
          layout_ = detail::PoolLayout(device_, direct_->alignment_bytes());
        } else if (policy != MemoryPoolPolicy::OnDemand) {
          throw std::invalid_argument("invalid legacy allocation policy");
        }
      }
    } catch (...) {
      if (stream_)
        warn(runtime::StreamDestroy(stream_), "partial stream destroy");
      throw;
    }
    query_capture_ = caps.capture_query;
    query_error_ = caps.last_error;
    query_stream_ = caps.stream_query;
    // The public single-stream allocator also orders previous uses on its
    // stream. The multi-stream cache orders those itself and only needs a
    // bridge on a cold asynchronous allocation.
    if (growth == Growth::PoolStream) {
      order_consumers_ = device_.type() != Device::Type::kCpu;
      if (!arena_ && device_.type() == Device::Type::kNvidia &&
          caps.async_allocation)
        allocation_stream_ = stream_;
    } else if (caps.async_allocation) {
      allocation_stream_ = stream_;
      order_consumers_ = true;
    }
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
  runtime::Error allocate_block_(void** ptr, std::size_t size,
                                 bool allow_retry) {
    if (arena_) {
      bool capture = detail::managed_capture_active();
      if (query_capture_ && !capture) {
        runtime::CaptureState status;
        detail::Check(runtime::StreamGetCaptureState(stream_, &status),
                      "query pool stream capture");
        capture = status != runtime::CaptureState::Detached;
      }
      try {
        *ptr = arena_->borrow_(size, stream_, capture);
      } catch (const std::bad_alloc&) {
        if (allow_retry && !capture) throw Exhausted{};
        throw;
      }
      return runtime::kSuccess;
    }
    check_growth_();
    // A stale CUDA error does not mean this allocation failed. Only
    // classify and consume OOM when it is attributable to this attempt.
    const auto pending = allocation_policy(
        device_.type(), [](auto p) { return p.pending(); }, runtime::kSuccess);
    const auto e = allocation_stream_ ? runtime::NativeMallocAsync(
                                            ptr, size, allocation_stream_)
                                      : runtime::NativeMalloc(ptr, size);
    if (e == runtime::kSuccess || *ptr || pending != runtime::kSuccess)
      return e;
    auto retry = allocation_policy(
        device_.type(), [&](auto p) { return p.retry(e, size); }, e);
    if (retry == runtime::kSuccess) {
      if (!allow_retry) return e;
      throw Exhausted(e);
    }
    return retry;
  }
  runtime::Error free_block_(const Block& block) {
    if (arena_) {
      arena_->return_slice_(block.ptr);
      return runtime::kSuccess;
    }
    std::optional<detail::PhysicalPhase> phase;
    if (!allocation_stream_ && device_.type() != Device::Type::kCpu)
      phase.emplace();
    return submit_free_(block);
  }

  runtime::Error submit_free_(const Block& block) {
    const auto status =
        allocation_stream_ != nullptr
            ? runtime::NativeFreeAsync(block.native, allocation_stream_)
            : runtime::NativeFree(block.native);
    // CUDA can report errors from earlier work. Even querying pointer
    // attributes after cudaFreeAsync is undefined. Never infer ownership
    // from the error code, or retry an address the SDK may have recycled.
    if (status != runtime::kSuccess) {
      detail::PhysicalPhase::report(status, block.native_bytes);
      std::lock_guard<std::mutex> lock(mutex_);
      ++free_diagnostics_.ambiguous_blocks;
      free_diagnostics_.ambiguous_bytes += block.native_bytes;
      free_diagnostics_.last_error = status;
    }
    return status;
  }
  // Padding can push a tensor over a native page boundary, changing the
  // layout of every subsequent tensor. Keep the original SDK request when
  // it already provides the alignment. Check every new base, even after
  // earlier successes. A mismatch switches future growth to padded segments.
  void grow_(Block& block, bool allow_retry) {
    auto allocate = [&](std::size_t bytes) {
      block.native_bytes = bytes;
      detail::Check(allocate_block_(&block.native, bytes, allow_retry),
                    "allocate pool block");
    };
    if (needs_padding_.load(std::memory_order_relaxed)) {
      allocate(layout_.physical(block.size));
    } else {
      allocate(block.size);
      if (layout_.padding && layout_.offset(block.native)) {
        needs_padding_.store(true, std::memory_order_relaxed);
        auto status = free_block_(block);
        block.native = nullptr;  // Never resubmit even an ambiguous free.
        detail::Check(status, "release unaligned pool block");
        allocate(layout_.physical(block.size));
      }
    }
    block.ptr = layout_.start(block.native);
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
      all_blocks_.erase(b.ptr);
      return;
    }
    if (arena_ && !b.pin_count) {
      auto* ptr = b.ptr;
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
    auto block = std::make_shared<Block>();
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
        block->direct = direct_->allocate_shared(size, stream_);
        block->ptr = block->direct.get();
      } else if (arena_) {
        detail::Check(allocate_block_(&block->ptr, requested, allow_retry),
                      "borrow arena slice");
      } else {
        grow_(*block, allow_retry);
      }
      lock.lock();
      all_blocks_.emplace(block->ptr, block);
      split_(*block, size);
      freeze_for_capture_(block);
    } catch (...) {
      if (!lock.owns_lock()) lock.lock();
      if (block->ptr || block->native) {
        if (block->after) {
          cached_.remove(block->after);
          merge_(*block, *block->after);
        }
        all_blocks_.erase(block->ptr);
        lock.unlock();
        if (!direct_) free_block_(*block);
      }
      throw;
    }
    return static_cast<std::byte*>(block->ptr);
  }
  void evict_(const std::shared_ptr<Block>& block, uint64_t epoch,
              bool fenced = false) {
    std::optional<detail::PhysicalPhase> phase;
    if (!fenced && !allocation_stream_ &&
        device_.type() != Device::Type::kCpu) {
      phase.emplace();
      if (order_consumers_)
        detail::Check(runtime::StreamSynchronize(stream_),
                      "wait before pool free");
    }
    if (query_error_)
      detail::Check(runtime::PeekAtLastError(),
                    "pending error before pool free");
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
    auto status = submit_free_(*block);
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
      throw std::runtime_error("Double free detected in ReusableMemoryPool");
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
      bytes +=
          (arena_ || direct_) ? entry.second->size : entry.second->native_bytes;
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
        submit_free_(root);
      }
      if (free_diagnostics_.ambiguous_blocks)
        std::fprintf(stderr,
                     "ReusableMemoryPool uncertain free outcome for %zu "
                     "blocks (%zu bytes), last error=%lld\n",
                     free_diagnostics_.ambiguous_blocks,
                     free_diagnostics_.ambiguous_bytes,
                     static_cast<long long>(free_diagnostics_.last_error));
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
      std::fprintf(stderr,
                   "ReusableMemoryPool cleanup resources retained: %s\n",
                   error.what());
    } catch (...) {
      detail::PhysicalPhase::report(static_cast<runtime::Error>(1),
                                    retained_bytes());
      std::fprintf(
          stderr,
          "ReusableMemoryPool cleanup resources retained: unknown error\n");
    }
  }
};

struct ReusableMemoryPool::PinState {
  std::shared_ptr<State> owner;
  std::vector<std::shared_ptr<State::Block>> blocks;
  PinState(std::shared_ptr<State> state,
           std::vector<std::shared_ptr<State::Block>> retained) noexcept
      : owner(std::move(state)), blocks(std::move(retained)) {}
  ~PinState() noexcept { owner->release_frozen_blocks_(blocks); }
};
ReusableMemoryPool::PinLease::PinLease(std::shared_ptr<PinState> state) noexcept
    : state_(std::move(state)) {}
ReusableMemoryPool::PinLease::~PinLease() noexcept = default;
ReusableMemoryPool::ReusableMemoryPool(Device device)
    : ReusableMemoryPool(device, detail::DefaultMemoryOptions().policy) {}
ReusableMemoryPool::ReusableMemoryPool(Device device, MemoryPoolPolicy policy)
    : ReusableMemoryPool(device, Growth::PoolStream, std::nullopt, policy) {}
ReusableMemoryPool::ReusableMemoryPool(Device device, Alignment alignment)
    : ReusableMemoryPool(device, Growth::PoolStream, alignment.bytes,
                         detail::DefaultMemoryOptions().policy) {}
ReusableMemoryPool::ReusableMemoryPool(Device device, Growth growth,
                                       std::optional<std::size_t> alignment,
                                       MemoryPoolPolicy policy)
    : state_(growth == Growth::Adaptive
                 ? std::make_shared<State>(device, growth, alignment, policy)
                 : std::shared_ptr<State>(
                       new State(device, growth, alignment, policy),
                       State::dispose)) {}
ReusableMemoryPool::~ReusableMemoryPool() noexcept = default;
Device ReusableMemoryPool::device() const { return state_->device_; }
runtime::Stream ReusableMemoryPool::stream() const { return state_->stream_; }
std::size_t ReusableMemoryPool::retained_bytes_() const noexcept {
  return state_->retained_bytes();
}
std::size_t ReusableMemoryPool::alignment_bytes() const noexcept {
  return state_->layout_.alignment;
}
std::byte* ReusableMemoryPool::allocate(std::size_t size) {
  return allocate_on_stream(size, stream());
}
std::byte* ReusableMemoryPool::allocate_exact(std::size_t size) {
  return allocate_with_retry_(size, stream(), {}, true);
}
std::byte* ReusableMemoryPool::allocate_on_stream(std::size_t size,
                                                  runtime::Stream consumer) {
  return allocate_on_stream(size, consumer, {});
}
std::byte* ReusableMemoryPool::allocate_on_stream(
    std::size_t size, runtime::Stream consumer,
    const MemoryPressureHandler& reclaim) {
  return allocate_with_retry_(size, consumer, reclaim, false);
}

std::byte* ReusableMemoryPool::allocate_with_retry_(
    std::size_t size, runtime::Stream consumer,
    const MemoryPressureHandler& reclaim, bool exact, std::size_t* segment) {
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
    // The caller owns any excess capacity and indexes it immediately.
    auto growth = detail::PlanGrowth(device(), size, segment ? *segment : 0,
                                     state_->layout_);
    if (growth.reclaim_idle) {
      check_detached();
      reclaim();
      trim();
    }
    ptr = state_->allocate_impl_(growth.bytes, exact);
    if (segment) *segment = growth.bytes;
  } catch (const Exhausted&) {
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
    if (segment) *segment = size;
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

bool ReusableMemoryPool::can_reuse_queued(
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
void ReusableMemoryPool::deallocate(std::byte* ptr) { state_->deallocate(ptr); }
std::size_t ReusableMemoryPool::retain_allocation(void* ptr) {
  return state_->retain_allocation(ptr);
}
void ReusableMemoryPool::begin_pin_mode() {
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
std::shared_ptr<ReusableMemoryPool::PinLease>
ReusableMemoryPool::commit_pin_mode() {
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
void ReusableMemoryPool::cancel_pin_mode() {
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
bool ReusableMemoryPool::retain_for_capture(void* ptr) {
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
std::size_t ReusableMemoryPool::pinned_bytes() {
  std::lock_guard<std::mutex> lock(state_->mutex_);
  std::size_t bytes = 0;
  for (const auto& entry : state_->all_blocks_)
    if (entry.second->pin_count > 0) bytes += entry.second->size;
  return bytes;
}
PoolFreeDiagnostics ReusableMemoryPool::free_diagnostics() const {
  if (state_->direct_) return state_->direct_->free_diagnostics();
  std::lock_guard<std::mutex> lock(state_->mutex_);
  return state_->free_diagnostics_;
}
void ReusableMemoryPool::trim() {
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
  if (!candidates.empty() && !state_->allocation_stream_ &&
      device().type() != Device::Type::kCpu)
    phase.emplace();
  // A host Free need not fence device work. Snapshot first and reject
  // blocks checked out again during the wait. A failed fence consumes
  // nothing. Adaptive backing already has a multi-stream checkpoint.
  if (!candidates.empty() && !state_->allocation_stream_ &&
      state_->order_consumers_)
    detail::Check(runtime::StreamSynchronize(stream()),
                  "wait before pool free");
  for (const auto& candidate : candidates)
    state_->evict_(candidate.block, candidate.generation, true);
  const auto diag = free_diagnostics();
  if (diag.ambiguous_blocks)
    throw std::runtime_error(
        "uncertain pool free outcome for " +
        std::to_string(diag.ambiguous_blocks) + " blocks, last error=" +
        std::to_string(static_cast<long long>(diag.last_error)));
}

}  // namespace infini::rt
