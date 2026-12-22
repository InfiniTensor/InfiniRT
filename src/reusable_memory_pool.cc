#include <infini/rt/device_guard.h>
#include <infini/rt/reusable_memory_pool.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "capture_scope.h"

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

struct ReusableMemoryPool::State {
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
  };
  Device device_;
  runtime::Stream stream_ = nullptr;
  runtime::Stream allocation_stream_ = nullptr;
  // Only the eager multi-stream pool already waits for every former user.
  bool order_consumers_;
  bool query_capture_ = false;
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

  State(Device device, bool stream_ordered_growth)
      : device_(device),
        order_consumers_(stream_ordered_growth &&
                         device.type() != Device::Type::kCpu) {
    size_classes_ = {
        {32 * 1024, {}},         {256 * 1024, {}},       {1 * 1024 * 1024, {}},
        {2 * 1024 * 1024, {}},   {4 * 1024 * 1024, {}},  {8 * 1024 * 1024, {}},
        {16 * 1024 * 1024, {}},  {32 * 1024 * 1024, {}}, {64 * 1024 * 1024, {}},
        {128 * 1024 * 1024, {}}, {256 * 1024 * 1024, {}}};
    if (device_.type() == Device::Type::kCount)
      throw std::invalid_argument("invalid pool device type");
    DeviceGuard guard{device_.type(), device_.index(), true};
    const auto status = runtime::StreamCreate(&stream_);
    if (status != runtime::kSuccess && stream_ != nullptr) {
      warn(runtime::StreamDestroy(stream_), "partial stream destroy");
      stream_ = nullptr;
    }
    check(status, "create pool stream");
    query_capture_ = runtime::GetExtensionCapabilities().capture_query;
    if (stream_ordered_growth && device_.type() == Device::Type::kNvidia)
      allocation_stream_ = stream_;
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
  runtime::Error free_block_(void* ptr) {
    return allocation_stream_ != nullptr
               ? runtime::FreeAsync(ptr, allocation_stream_)
               : runtime::Free(ptr);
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
  std::byte* allocate_impl_(std::size_t size, bool exact,
                            bool cache_only = false) {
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
        if (cache_only) return nullptr;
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
        } catch (...) {
          if (block->ptr) {
            all_blocks_.erase(block->ptr);
            (void)free_block_(block->ptr);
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
    if (cache_only) return nullptr;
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
        (void)free_block_(block->ptr);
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
  ~State() noexcept {
    // The final shared owner, not the user-facing pool object, closes the
    // queue. Never free backing storage if completion cannot be established.
    try {
      DeviceGuard guard{device_.type(), device_.index(), true};
      if (stream_) {
        const auto status = runtime::StreamSynchronize(stream_);
        if (status != runtime::kSuccess) {
          warn(status, "drain before release; resources retained");
          return;
        }
      }
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto& entry : all_blocks_)
        if (entry.second->ptr)
          warn(free_block_(entry.second->ptr), "free block");
      if (stream_) {
        const auto status = runtime::StreamSynchronize(stream_);
        if (status != runtime::kSuccess) {
          warn(status, "complete frees; stream retained");
          return;
        }
        warn(runtime::StreamDestroy(stream_), "destroy stream");
        stream_ = nullptr;
      }
    } catch (const std::exception& error) {
      std::fprintf(stderr,
                   "ReusableMemoryPool cleanup resources retained: %s\n",
                   error.what());
    } catch (...) {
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
    : state_(std::make_shared<State>(device, growth == Growth::PoolStream)) {}
ReusableMemoryPool::~ReusableMemoryPool() noexcept = default;
Device ReusableMemoryPool::device() const { return state_->device_; }
runtime::Stream ReusableMemoryPool::stream() const { return state_->stream_; }
std::byte* ReusableMemoryPool::try_allocate_cached_(std::size_t size) {
  return state_->allocate_impl_(size, false, true);
}
std::byte* ReusableMemoryPool::allocate(std::size_t size) {
  DeviceGuard guard{state_->device_.type(), state_->device_.index(), true};
  return state_->allocate_impl_(size, false);
}
std::byte* ReusableMemoryPool::allocate_exact(std::size_t size) {
  DeviceGuard guard{state_->device_.type(), state_->device_.index(), true};
  return state_->allocate_impl_(size, true);
}
std::byte* ReusableMemoryPool::allocate_on_stream(std::size_t size,
                                                  runtime::Stream consumer) {
  return allocate_on_stream(size, consumer, {});
}
std::byte* ReusableMemoryPool::allocate_on_stream(
    std::size_t size, runtime::Stream consumer,
    const MemoryPressureHandler& reclaim) {
  DeviceGuard guard(device().type(), device().index(), true);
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
      DeviceGuard callback(device().type(), device().index(), true);
      reclaim();
    }
    // Re-select the pool device before retrying and before bridging streams.
    DeviceGuard restore(device().type(), device().index(), true);
    check_detached();
    trim();
    ptr = state_->allocate_impl_(size, false);
  }
  if (ptr && state_->order_consumers_ && consumer != stream()) {
    DeviceGuard bridge(device().type(), device().index(), true);
    runtime::Event ready = nullptr;
    try {
      check(runtime::EventCreate(&ready), "allocation readiness");
      check(runtime::EventRecord(ready, stream()), "record allocation");
      check(runtime::StreamWaitEvent(consumer, ready, 0),
            "wait for allocation");
      check(runtime::EventDestroy(std::exchange(ready, nullptr)),
            "destroy readiness event");
    } catch (...) {
      if (ready)
        warn(runtime::EventDestroy(ready), "destroy allocation readiness");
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
void ReusableMemoryPool::trim() {
  if (device().type() != Device::Type::kCpu && detail::managed_capture_active())
    throw std::logic_error("pool trim during managed capture");
  DeviceGuard guard{state_->device_.type(), state_->device_.index(), true};
  if (state_->query_capture_) {
    runtime::CaptureState capture;
    check(runtime::StreamGetCaptureState(stream(), &capture), "query capture");
    if (capture != runtime::CaptureState::Detached)
      throw std::logic_error("pool trim during capture");
  }
  std::lock_guard<std::mutex> lock(state_->mutex_);
  for (auto& cls : state_->size_classes_) {
    for (auto it = cls.free_blocks.begin(); it != cls.free_blocks.end();) {
      if ((*it)->pin_count == 0) {
        auto block = *it;
        it = cls.free_blocks.erase(it);
        state_->all_blocks_.erase(block->ptr);
        check(state_->free_block_(block->ptr), "trim size-class block");
      } else
        ++it;
    }
  }
  for (auto it = state_->large_blocks_.begin();
       it != state_->large_blocks_.end();) {
    if ((*it)->pin_count == 0 && !(*it)->in_use) {
      auto block = *it;
      it = state_->large_blocks_.erase(it);
      state_->all_blocks_.erase(block->ptr);
      check(state_->free_block_(block->ptr), "trim large/exact block");
    } else
      ++it;
  }
}

}  // namespace infini::rt
