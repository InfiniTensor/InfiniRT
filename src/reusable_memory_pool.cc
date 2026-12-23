#include <infini/rt/reusable_memory_pool.h>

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
#include "extension_capabilities.h"
#include "reclamation.h"
#include "stream_dependency.h"

namespace infini::rt {
namespace {
void check(runtime::Error status, const char* operation) {
  if (status != runtime::kSuccess)
    throw std::runtime_error(std::string(operation) +
                             " failed with error code " +
                             std::to_string(static_cast<long long>(status)));
}
void warn(runtime::Error status, const char* operation) noexcept {
  if (status != runtime::kSuccess)
    std::fprintf(stderr, "ReusableMemoryPool cleanup %s error=%lld\n",
                 operation, static_cast<long long>(status));
}
std::size_t align_up(std::size_t size, std::size_t alignment) {
  if (size > std::numeric_limits<std::size_t>::max() - (alignment - 1))
    throw std::length_error("allocator request exceeds addressable size");
  return (size + alignment - 1) / alignment * alignment;
}
constexpr std::size_t kMiB = 1024 * 1024;
constexpr std::size_t kBuckets[] = {32 * 1024, 256 * 1024, kMiB,      2 * kMiB,
                                    4 * kMiB,  8 * kMiB,   16 * kMiB, 32 * kMiB,
                                    64 * kMiB, 128 * kMiB, 256 * kMiB};
// Optional native policies stay in InfiniRT. Unqualified backends fail closed.
template <class Native, class = void>
struct AllocationPolicy {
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

template <class Fn>
runtime::Error allocation_policy(Device::Type device, Fn&& fn,
                                 runtime::Error fallback) {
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

struct Exhausted : std::runtime_error {
  explicit Exhausted(runtime::Error status)
      : std::runtime_error("pool out of memory, status=" +
                           std::to_string(static_cast<long long>(status))) {}
};

struct ReusableMemoryPool::State : detail::ReclaimNode {
  struct Block {
    enum class Kind { SizeClass, Large, Exact };
    void* ptr = nullptr;
    std::size_t size = 0;
    Kind kind = Kind::Large;
    std::size_t class_index = 0;
    std::size_t pin_count = 0;
    bool in_use = false;
    std::size_t use_count = 0;
    uint64_t allocation_capture_generation = 0;
  };
  struct SizeClass {
    std::size_t block_size;
    std::vector<std::shared_ptr<Block>> free_blocks;
    std::size_t block_count = 0;

    // Reserve a return slot for every outstanding block before acquiring
    // backing memory. A checkout rollback must work under sustained host OOM.
    void reserve_return_slot() {
      if (block_count == free_blocks.capacity())
        free_blocks.reserve(2 * block_count + 1);
    }
  };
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
  std::vector<SizeClass> size_classes_;
  std::vector<std::shared_ptr<Block>> large_blocks_;
  std::unordered_map<void*, std::shared_ptr<Block>> all_blocks_;
  std::vector<std::shared_ptr<Block>> capture_frozen_blocks_;
  std::unordered_set<Block*> capture_frozen_block_set_;
  std::mutex mutex_;

  State(Device device, Growth growth) : device_(device) {
    for (auto bytes : kBuckets) size_classes_.push_back({bytes, {}});
    if (device_.type() == Device::Type::kCount)
      throw std::invalid_argument("invalid pool device type");
    detail::DeviceScope guard{device_.type(), device_.index(), true};
    runtime::ExtensionCapabilities caps;
    try {
      check(runtime::StreamCreate(&stream_), "create pool stream");
      caps = runtime::GetExtensionCapabilities();
      // Adaptive pools are reclaimed inside Cache's own context binding.
      // Legacy pools keep device-only cleanup if context lookup fails.
      if (growth == Growth::PoolStream) {
        if (caps.stream_context)
          context_ = runtime::PoolContext(stream_);
        else if (caps.current_context)
          context_ = runtime::AllocationContext(device_);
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
      if (device_.type() == Device::Type::kNvidia) allocation_stream_ = stream_;
    } else if (caps.async_allocation) {
      allocation_stream_ = stream_;
      order_consumers_ = true;
    }
  }

  runtime::Error allocate_block_(void** ptr, std::size_t size) {
    if (device_.type() != Device::Type::kCpu &&
        detail::managed_capture_active())
      throw std::runtime_error("pool cannot grow during managed capture");
    if (query_capture_) {
      runtime::CaptureState status;
      check(runtime::StreamGetCaptureState(stream_, &status),
            "query pool stream capture");
      if (status != runtime::CaptureState::Detached)
        throw std::runtime_error(
            "pool cannot grow during capture; preallocate blocks before "
            "capture");
    }
    // A stale CUDA error does not mean this allocation failed. Only
    // classify and consume OOM when it is attributable to this attempt.
    const auto pending = allocation_policy(
        device_.type(), [](auto p) { return p.pending(); }, runtime::kSuccess);
    const auto e = allocation_stream_
                       ? runtime::MallocAsync(ptr, size, allocation_stream_)
                       : runtime::Malloc(ptr, size);
    if (e == runtime::kSuccess || *ptr || pending != runtime::kSuccess)
      return e;
    auto retry = allocation_policy(
        device_.type(), [&](auto p) { return p.retry(e, size); }, e);
    if (retry == runtime::kSuccess) {
      if (pinned_mode_ || recovering_) return e;
      throw Exhausted(e);
    }
    return retry;
  }
  void free_block_(const Block& block) {
    // Covers synchronous trim and rollback as well as final disposal.
    std::optional<detail::PhysicalPhase> phase;
    if (!allocation_stream_ && device_.type() != Device::Type::kCpu)
      phase.emplace();
    const auto status = allocation_stream_ != nullptr
                            ? runtime::FreeAsync(block.ptr, allocation_stream_)
                            : runtime::Free(block.ptr);
    // CUDA can report errors from earlier work. Even querying pointer
    // attributes after cudaFreeAsync is undefined. Never infer ownership
    // from the error code, or retry an address the SDK may have recycled.
    if (status != runtime::kSuccess) {
      detail::PhysicalPhase::report(status, block.size);
      ++free_diagnostics_.ambiguous_blocks;
      free_diagnostics_.ambiguous_bytes += block.size;
      free_diagnostics_.last_error = status;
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
      ++block->pin_count;
    }
  }
  void release_frozen_blocks_(
      const std::vector<std::shared_ptr<Block>>& blocks) noexcept {
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      for (const auto& block : blocks)
        if (block->pin_count > 0) --block->pin_count;
    } catch (...) {
    }
  }
  std::byte* allocate_impl_(std::size_t size, bool exact) {
    if (size == 0) {
      if (exact)
        throw std::invalid_argument("exact allocator request must be nonzero");
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    size = align_up(size, 256);
    const uint64_t generation =
        pinned_mode_ && pin_owner_ == std::this_thread::get_id()
            ? capture_generation_
            : 0;
    std::shared_ptr<Block> block;
    for (std::size_t class_index = 0;
         !exact && class_index < size_classes_.size(); ++class_index) {
      auto& cls = size_classes_[class_index];
      if (size <= cls.block_size) {
        const auto free_block = std::find_if(
            cls.free_blocks.begin(), cls.free_blocks.end(),
            [](const auto& candidate) { return !candidate->in_use; });
        if (free_block != cls.free_blocks.end()) {
          block = *free_block;
          freeze_for_capture_(block);
          block->allocation_capture_generation = generation;
          cls.free_blocks.erase(free_block);
          block->in_use = true;
          block->use_count = 1;
          return reinterpret_cast<std::byte*>(block->ptr);
        }
        cls.reserve_return_slot();
        block = std::make_shared<Block>();
        block->size = cls.block_size;
        block->kind = Block::Kind::SizeClass;
        block->class_index = class_index;
        block->in_use = true;
        block->use_count = 1;
        try {
          check(allocate_block_(&block->ptr, block->size),
                "allocate size-class block");
          all_blocks_.emplace(block->ptr, block);
          freeze_for_capture_(block);
          block->allocation_capture_generation = generation;
          ++cls.block_count;
        } catch (...) {
          if (block->ptr) {
            all_blocks_.erase(block->ptr);
            free_block_(*block);
          }
          throw;
        }
        return reinterpret_cast<std::byte*>(block->ptr);
      }
    }
    // Pinned free blocks remain reusable after their logical owners release
    // them: pinning preserves the address, not exclusive graph ownership.
    auto it = std::find_if(
        large_blocks_.begin(), large_blocks_.end(),
        [size, exact](const std::shared_ptr<Block>& candidate) {
          return !candidate->in_use &&
                 candidate->kind ==
                     (exact ? Block::Kind::Exact : Block::Kind::Large) &&
                 (exact ? candidate->size == size : candidate->size >= size);
        });
    if (it != large_blocks_.end()) {
      block = *it;
      freeze_for_capture_(block);
      block->allocation_capture_generation = generation;
      block->in_use = true;
      block->use_count = 1;
      return reinterpret_cast<std::byte*>(block->ptr);
    }
    block = std::make_shared<Block>();
    block->size = size;
    block->kind = exact ? Block::Kind::Exact : Block::Kind::Large;
    block->in_use = true;
    block->use_count = 1;
    try {
      check(allocate_block_(&block->ptr, block->size),
            "allocate large/exact block");
      all_blocks_.emplace(block->ptr, block);
      large_blocks_.push_back(block);
      freeze_for_capture_(block);
      block->allocation_capture_generation = generation;
    } catch (...) {
      if (block->ptr) {
        large_blocks_.erase(
            std::remove(large_blocks_.begin(), large_blocks_.end(), block),
            large_blocks_.end());
        all_blocks_.erase(block->ptr);
        free_block_(*block);
      }
      throw;
    }
    return reinterpret_cast<std::byte*>(block->ptr);
  }
  void deallocate(std::byte* ptr) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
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
    if (block->kind == Block::Kind::SizeClass)
      size_classes_[block->class_index].free_blocks.push_back(block);
    block->use_count = 0;
    block->in_use = false;
  }
  std::size_t retain_allocation(void* ptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = all_blocks_.find(ptr);
    if (it == all_blocks_.end())
      throw std::runtime_error("Pointer not allocated by this allocator");
    auto block = it->second;
    if (block->kind == Block::Kind::SizeClass) {
      auto& free_blocks = size_classes_[block->class_index].free_blocks;
      free_blocks.erase(
          std::remove(free_blocks.begin(), free_blocks.end(), block),
          free_blocks.end());
    }
    block->in_use = true;
    ++block->use_count;
    return block->size;
  }
  // Only the last owner calls this. Count physical allocations once,
  // including unused bins, oversized blocks and pinned allocations.
  std::size_t retained_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const auto& entry : all_blocks_) bytes += entry.second->size;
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
    // The final shared owner, not the user-facing pool object, closes the
    // queue. Never free backing storage if completion cannot be established.
    std::optional<detail::PhysicalPhase> phase;
    if (device_.type() != Device::Type::kCpu) phase.emplace();
    try {
      detail::PoolCleanupScope guard(device_, context_);
      if (stream_) {
        const auto status = runtime::StreamSynchronize(stream_);
        if (status != runtime::kSuccess) {
          detail::PhysicalPhase::report(status, retained_bytes());
          warn(status, "drain before release; resources retained");
          return;
        }
      }
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto& entry : all_blocks_)
        if (entry.second->ptr) free_block_(*entry.second);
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
    : ReusableMemoryPool(device, Growth::PoolStream) {}
ReusableMemoryPool::ReusableMemoryPool(Device device, Growth growth)
    : state_(growth == Growth::Adaptive
                 ? std::make_shared<State>(device, growth)
                 : std::shared_ptr<State>(new State(device, growth),
                                          State::dispose)) {}
ReusableMemoryPool::~ReusableMemoryPool() noexcept = default;
Device ReusableMemoryPool::device() const { return state_->device_; }
runtime::Stream ReusableMemoryPool::stream() const { return state_->stream_; }
std::size_t ReusableMemoryPool::retained_bytes_() const noexcept {
  return state_->retained_bytes();
}
std::size_t ReusableMemoryPool::bucket_size_(std::size_t size) {
  for (auto bytes : kBuckets)
    if (size <= bytes) return bytes;
  return align_up(size, 256);
}
std::byte* ReusableMemoryPool::allocate(std::size_t size) {
  detail::DeviceScope guard{state_->device_.type(), state_->device_.index(),
                            true};
  return state_->allocate_impl_(size, false);
}
std::byte* ReusableMemoryPool::allocate_exact(std::size_t size) {
  detail::DeviceScope guard{state_->device_.type(), state_->device_.index(),
                            true};
  return state_->allocate_impl_(size, true);
}
std::byte* ReusableMemoryPool::allocate_on_stream(std::size_t size,
                                                  runtime::Stream consumer) {
  return allocate_on_stream(size, consumer, {});
}
std::byte* ReusableMemoryPool::allocate_on_stream(
    std::size_t size, runtime::Stream consumer,
    const MemoryPressureHandler& reclaim) {
  detail::DeviceScope guard(device().type(), device().index(), true);
  auto check_detached = [&] {
    if (device().type() != Device::Type::kCpu &&
        detail::managed_capture_active())
      throw std::logic_error("consumer allocation during managed capture");
    if (!state_->query_capture_) return;
    for (auto s : {stream(), consumer}) {
      if (!s) continue;
      runtime::CaptureState capture;
      check(runtime::StreamGetCaptureState(s, &capture), "query capture");
      if (capture != runtime::CaptureState::Detached)
        throw std::logic_error("consumer allocation during capture");
    }
  };
  if (consumer != stream()) check_detached();
  std::byte* ptr = nullptr;
  try {
    ptr = state_->allocate_impl_(size, false);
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
    ptr = state_->allocate_impl_(size, false);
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
  return b.in_use && b.use_count == 1 && !b.pin_count &&
         b.kind != State::Block::Kind::Exact;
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
  std::lock_guard<std::mutex> lock(state_->mutex_);
  if (state_->pinned_mode_ && state_->pin_owner_ != std::this_thread::get_id())
    throw std::runtime_error(
        "cannot cancel allocator pin mode: another thread owns the graph "
        "capture");
  for (const auto& block : state_->capture_frozen_blocks_)
    if (block->pin_count > 0) --block->pin_count;
  state_->capture_frozen_blocks_.clear();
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
  std::lock_guard<std::mutex> lock(state_->mutex_);
  return state_->free_diagnostics_;
}
void ReusableMemoryPool::trim() {
  if (device().type() != Device::Type::kCpu && detail::managed_capture_active())
    throw std::logic_error("pool trim during managed capture");
  detail::DeviceScope guard{state_->device_.type(), state_->device_.index(),
                            true};
  if (state_->query_capture_) {
    runtime::CaptureState capture;
    check(runtime::StreamGetCaptureState(stream(), &capture), "query capture");
    if (capture != runtime::CaptureState::Detached)
      throw std::logic_error("pool trim during capture");
  }
  std::lock_guard<std::mutex> lock(state_->mutex_);
  auto trim_blocks = [&](auto& blocks, State::SizeClass* cls) {
    for (auto it = blocks.begin(); it != blocks.end();) {
      auto block = *it;
      if (block->pin_count || block->in_use) {
        ++it;
        continue;
      }
      // Preserve both indexes and the caller's pending error until a free
      // can actually be submitted. Never consume prior asynchronous errors.
      if (state_->query_error_)
        check(runtime::PeekAtLastError(), "pending error before pool free");
      it = blocks.erase(it);
      if (cls) --cls->block_count;
      state_->all_blocks_.erase(block->ptr);
      state_->free_block_(*block);
    }
  };
  for (auto& cls : state_->size_classes_) trim_blocks(cls.free_blocks, &cls);
  trim_blocks(state_->large_blocks_, nullptr);
  const auto& diag = state_->free_diagnostics_;
  if (diag.ambiguous_blocks)
    throw std::runtime_error(
        "uncertain pool free outcome for " +
        std::to_string(diag.ambiguous_blocks) + " blocks, last error=" +
        std::to_string(static_cast<long long>(diag.last_error)));
}

}  // namespace infini::rt
