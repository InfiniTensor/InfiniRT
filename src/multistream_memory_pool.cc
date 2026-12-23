#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "capture_scope.h"
#include "device_scope.h"
#include "explicit_stream.h"
#include "extension_capabilities.h"
#include "reclamation.h"
#include "stream_dependency.h"

namespace infini::rt {
namespace {
using runtime::Stream;

void RequireEager(Device device) {
  if (device.type() != Device::Type::kCpu && detail::managed_capture_active())
    throw std::logic_error("eager pool operation during managed capture");
}
}  // namespace

struct MultiStreamMemoryPool::State {
  struct Cache;
  explicit State(Device device);
  std::shared_ptr<Cache> cache;
};

struct MultiStreamMemoryPool::State::Cache : detail::ReclaimNode {
  // Stable nodes in blocks and bins let a final owner retire without
  // allocating memory, touching the SDK, or waiting for the device.
  struct Block;
  struct Lane {
    Block* head = nullptr;
    // Includes live blocks and blocks detached by an in-flight drain.
    std::size_t owners = 0;
  };
  struct Bin {
    // Keep the common single-stream case in the bin. Never move a lane:
    // live blocks and detached drain lists both point into it.
    Stream primary{};
    Lane first;
    std::map<Stream, Lane> extra;

    Lane* find(Stream stream) {
      if (first.owners && primary == stream) return &first;
      auto it = extra.find(stream);
      return it == extra.end() ? nullptr : &it->second;
    }

    Lane* retain(Stream stream) {
      auto* lane = find(stream);
      if (!lane) {
        if (!first.owners) {
          primary = stream;
          lane = &first;
        } else {
          lane = &extra[stream];
        }
      }
      ++lane->owners;
      return lane;
    }

    void drop(Stream stream, Lane* lane) {
      if (!--lane->owners && lane != &first) extra.erase(stream);
    }

    bool empty() const { return !first.owners && extra.empty(); }
  };
  struct Block {
    std::byte* ptr;
    std::size_t size;
    Bin* bin;
    Lane* lane;
    Stream primary;
    bool shared;
    bool live = true;
    Block* next = nullptr;
    std::vector<Stream> readers{};
  };

  explicit Cache(Device device)
      : pool(device, ReusableMemoryPool::Growth::Adaptive) {
    detail::DeviceScope guard(device.type(), device.index(), true);
    caps = runtime::GetExtensionCapabilities();
    if (caps.stream_context || caps.current_context) {
      context = caps.stream_context ? runtime::PoolContext(pool.stream())
                                    : runtime::AllocationContext(device);
      if (!context.valid())
        throw std::runtime_error(
            "cannot identify pool stream context, status=" +
            std::to_string(context.native_status));
    }
  }

  // Current-only backends can check the calling thread, but the caller
  // remains responsible for the ownership of each borrowed stream.
  void validate_context(Stream stream) const {
    if (caps.stream_context) {
      if (!context.matches(runtime::PoolContext(stream)))
        throw std::invalid_argument("stream outside pool context");
    } else if (caps.current_context) {
      auto current = runtime::AllocationContext(pool.device());
      if (!current.valid()) current = runtime::PoolContext(stream);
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

  Block& find(std::byte* ptr) {
    auto it = blocks.find(ptr);
    if (it == blocks.end() || !it->second.live)
      throw std::invalid_argument("allocation is not live in this pool");
    return it->second;
  }

  // Validate every source before changing stream order. On any failure the
  // old ownership remains intact, so a retry can safely repeat the joins.
  void join(Block& block, Stream target) {
    if (block.primary != target) validate(block.primary);
    for (auto reader : block.readers)
      if (reader != target) validate(reader);
    detail::OrderAfter(target, block.primary, caps.stream_query);
    for (auto reader : block.readers)
      detail::OrderAfter(target, reader, caps.stream_query);
    auto& bin = *block.bin;
    if (block.primary != target) {
      if (block.lane == &bin.first && bin.first.owners == 1 &&
          bin.extra.empty()) {
        bin.primary = target;
        if (!block.live) bin.first.head = block.next;
      } else {
        // Establish the destination before detaching the source. Growth
        // may throw, but the old lane remains available for retry.
        auto* lane = bin.retain(target);
        if (!block.live) block.lane->head = block.next;
        bin.drop(block.primary, block.lane);
        block.lane = lane;
      }
      block.primary = target;
    } else if (!block.live) {
      block.lane->head = block.next;
    }
    block.readers.clear();
  }

  Block* transferable(Lane& lane) {
    auto* head = lane.head;
#ifdef WITH_ASCEND
    // ACL cannot prove visibility with a stream query. Keep one block
    // local to each active stream until trim or allocation pressure.
    if (head && !head->next) {
      validate(head->primary);
      return nullptr;
    }
#endif
    return head;
  }

  Block* available(Bin& bin, Stream stream) {
    if (auto* lane = bin.find(stream); lane && lane->head) return lane->head;
    if (auto* block = transferable(bin.first)) return block;
    for (auto& entry : bin.extra)
      if (auto* block = transferable(entry.second)) return block;
    return nullptr;
  }

  std::byte* checkout(std::size_t bytes, Stream stream, bool shared) {
    if (!bytes) return nullptr;
    auto device = pool.device();
    RequireEager(device);
    detail::RequireExplicitStream(device, stream);
    // A cache hit runs no user callback and never selects another device.
    // Avoid setting the current device again on return. Growth has its
    // own device scope, and validate still checks the available context.
    std::optional<detail::DeviceScope> guard;
    int current = -1;
    if (runtime_device_type() != device.type() ||
        runtime::GetDevice(&current) != runtime::kSuccess ||
        current != device.index())
      guard.emplace(device.type(), device.index(), true);
    std::unique_lock<std::mutex> lock(mutex);
    validate(stream);
    const auto size = ReusableMemoryPool::bucket_size_(bytes);
    auto bin = bins.find(size);
    if (bin != bins.end()) {
      if (auto* block = available(bin->second, stream)) {
        if (block->primary == stream && block->readers.empty())
          block->lane->head = block->next;
        else
          join(*block, stream);
        block->next = nullptr;
        block->live = true;
        block->shared = shared;
        return block->ptr;
      }
    }

    // Growth may reclaim idle blocks and wait for device work. A concurrent
    // trim can clear the empty bins, so look up the lane again afterwards.
    lock.unlock();
    auto* data = pool.allocate_on_stream(bytes, stream, [this] { drain(); });
    Lane* reserved = nullptr;
    try {
      lock.lock();
      auto& current = bins[size];
      reserved = current.retain(stream);
      blocks.emplace(data,
                     Block{data, size, &current, reserved, stream, shared});
    } catch (...) {
      if (lock.owns_lock()) {
        auto it = bins.find(size);
        if (it != bins.end()) {
          if (reserved) it->second.drop(stream, reserved);
          if (it->second.empty()) bins.erase(it);
        }
        lock.unlock();
      }
      pool.deallocate(data);
      throw;
    }
    return data;
  }

  void use(std::byte* ptr, Stream stream, bool exclusive) {
    if (!ptr) return;
    auto device = pool.device();
    RequireEager(device);
    detail::RequireExplicitStream(device, stream);
    detail::DeviceScope guard(device.type(), device.index(), true);
    std::lock_guard<std::mutex> lock(mutex);
    auto& block = find(ptr);
    validate(stream);
    if (exclusive) {
      join(block, stream);
    } else if (block.primary != stream &&
               std::find(block.readers.begin(), block.readers.end(), stream) ==
                   block.readers.end()) {
      validate(block.primary);
      detail::OrderAfter(stream, block.primary, caps.stream_query);
      block.readers.push_back(stream);
    }
  }

  void release(std::byte* ptr, bool shared) {
    std::lock_guard<std::mutex> lock(mutex);
    auto& block = find(ptr);
    if (block.shared != shared)
      throw std::invalid_argument("allocation has a shared owner");
    block.live = false;
    block.next = block.lane->head;
    block.lane->head = &block;
    dirty = true;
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

  // Serialize checkpoint retries, but leave the cache available while
  // waiting. Only blocks detached before recording belong to this drain.
  void drain(bool disposing = false) {
    RequireEager(pool.device());
    // Check before detaching any blocks, even on an empty trim.
    validate_context(pool.stream());
    std::lock_guard<std::mutex> drain_lock(drain_mutex);
    if (!checkpoints.empty()) finish_checkpoints(disposing);
    std::unique_lock<std::mutex> lock(mutex);
    if (dirty && pool.device().type() != Device::Type::kCpu) {
      decltype(checkpoints) next;
      for (auto& entry : blocks) {
        auto& block = entry.second;
        if (block.live) continue;
        next.try_emplace(block.primary);
        for (auto reader : block.readers) next.try_emplace(reader);
      }
      checkpoints.swap(next);
    }
    dirty = false;
    Block* pending = nullptr;
    auto detach = [&](Lane& lane) {
      while (lane.head) {
        auto* block = lane.head;
        lane.head = block->next;
        block->next = pending;
        pending = block;
      }
    };
    for (auto& bin : bins) {
      detach(bin.second.first);
      for (auto& entry : bin.second.extra) detach(entry.second);
    }
    try {
      if (!checkpoints.empty()) {
        lock.unlock();
        finish_checkpoints(disposing);
        lock.lock();
      }
      while (pending) {
        auto* ptr = pending->ptr;
        pool.deallocate(ptr);
        pending->bin->drop(pending->primary, pending->lane);
        if (pending->bin->empty()) bins.erase(pending->size);
        pending = pending->next;
        blocks.erase(ptr);
      }
    } catch (...) {
      // Restore reuse without allocating. Keep unfinished events for retry.
      // Every subsequent release, including during the wait, sets dirty.
      if (!lock.owns_lock()) lock.lock();
      while (pending) {
        auto* block = pending;
        pending = block->next;
        block->next = block->lane->head;
        block->lane->head = block;
      }
      throw;
    }
  }

  static void dispose(Cache* state) noexcept {
    state->destroy = reclaim;
    if (!detail::Reclaimer::Scope::defer(state, state->pool.device(),
                                         state->pool.retained_bytes_()))
      reclaim(state);
  }

  static void reclaim(detail::ReclaimNode* node) noexcept {
    auto* state = static_cast<Cache*>(node);
    std::optional<detail::PhysicalPhase> phase;
    if (state->pool.device().type() != Device::Type::kCpu) phase.emplace();
    try {
      auto device = state->pool.device();
      detail::PoolCleanupScope guard(device, state->context);
      state->drain(true);
      if (!state->blocks.empty())
        throw std::logic_error("pool still has live allocations");
      delete state;
    } catch (FailedCheckpoint error) {
      detail::PhysicalPhase::report(error.status,
                                    state->pool.retained_bytes_());
      if (error.cleanup != runtime::kSuccess)
        detail::PhysicalPhase::report(error.cleanup, 0);
      std::fprintf(stderr,
                   "MultiStreamMemoryPool retains resources: checkpoint "
                   "error=%lld\n",
                   static_cast<long long>(error.status));
    } catch (const std::exception& error) {
      detail::PhysicalPhase::report(static_cast<runtime::Error>(1),
                                    state->pool.retained_bytes_());
      std::fprintf(stderr, "MultiStreamMemoryPool retains resources: %s\n",
                   error.what());
    } catch (...) {
      detail::PhysicalPhase::report(static_cast<runtime::Error>(1),
                                    state->pool.retained_bytes_());
      std::fputs(
          "MultiStreamMemoryPool retains resources after cleanup failure\n",
          stderr);
    }
  }

  ReusableMemoryPool pool;
  runtime::ExtensionCapabilities caps;
  runtime::GraphContext context;
  std::mutex mutex;
  std::map<std::size_t, Bin> bins;
  std::unordered_map<std::byte*, Block> blocks;
  std::mutex drain_mutex;
  std::map<Stream, runtime::Event> checkpoints;
  bool dirty = false;
};

MultiStreamMemoryPool::State::State(Device device)
    : cache(new Cache(device), Cache::dispose) {}

MultiStreamMemoryPool::MultiStreamMemoryPool(Device device)
    : state_(std::make_unique<State>(device)) {}

MultiStreamMemoryPool::~MultiStreamMemoryPool() noexcept = default;

std::byte* MultiStreamMemoryPool::allocate(std::size_t bytes, Stream stream) {
  return state_->cache->checkout(bytes, stream, false);
}

std::shared_ptr<std::byte> MultiStreamMemoryPool::allocate_shared(
    std::size_t bytes, Stream stream) {
  auto* ptr = state_->cache->checkout(bytes, stream, true);
  if (!ptr) return {};
  return {ptr, [state = state_->cache](std::byte* data) mutable noexcept {
            state->release(data, true);
            state.reset();
          }};
}

void MultiStreamMemoryPool::record_use(std::byte* ptr, Stream stream) {
  state_->cache->use(ptr, stream, false);
}

void MultiStreamMemoryPool::acquire(std::byte* ptr, Stream stream) {
  state_->cache->use(ptr, stream, true);
}

void MultiStreamMemoryPool::release(std::byte* ptr) {
  if (!ptr) return;
  RequireEager(state_->cache->pool.device());
  state_->cache->release(ptr, false);
}

void MultiStreamMemoryPool::trim() {
  auto device = state_->cache->pool.device();
  detail::DeviceScope guard(device.type(), device.index(), true);
  state_->cache->drain();
  state_->cache->pool.trim();
}

PoolFreeDiagnostics MultiStreamMemoryPool::free_diagnostics() const {
  return state_->cache->pool.free_diagnostics();
}

}  // namespace infini::rt
