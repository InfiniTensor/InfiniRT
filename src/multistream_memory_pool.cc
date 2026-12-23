#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "capture_scope.h"
#include "device_scope.h"
#include "explicit_stream.h"
#include "extension_capabilities.h"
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

struct MultiStreamMemoryPool::State::Cache {
  // Stable nodes in blocks and bins let a final owner retire without
  // allocating memory, touching the SDK, or waiting for the device.
  struct Block;
  struct Lane {
    Block* head = nullptr;
  };
  using Bin = std::map<Stream, Lane>;
  struct Block {
    std::byte* ptr;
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
    if (caps.stream_context) context = runtime::PoolContext(pool.stream());
  }

  void validate(Stream stream) const {
    if (caps.stream_context && !context.matches(runtime::PoolContext(stream)))
      throw std::invalid_argument("stream outside pool context");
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
  void join(Block& block, Stream target, Lane& lane) {
    if (block.primary != target) validate(block.primary);
    for (auto reader : block.readers)
      if (reader != target) validate(reader);
    detail::OrderAfter(target, block.primary, caps.stream_query);
    for (auto reader : block.readers)
      detail::OrderAfter(target, reader, caps.stream_query);
    block.readers.clear();
    block.primary = target;
    block.lane = &lane;
  }

  std::byte* checkout(std::size_t bytes, Stream stream, bool shared) {
    if (!bytes) return nullptr;
    auto device = pool.device();
    RequireEager(device);
    detail::RequireExplicitStream(device, stream);
    detail::DeviceScope guard(device.type(), device.index(), true);
    std::lock_guard<std::mutex> lock(mutex);
    validate(stream);
    auto& bin = bins[ReusableMemoryPool::bucket_size_(bytes)];
    auto& target = bin[stream];
    Lane* source = &target;
    if (!source->head) {
      for (auto& entry : bin)
        if (entry.second.head) {
#ifdef WITH_ASCEND
          // ACL cannot prove visibility with a stream query. Keep one
          // block local to each active stream instead of bouncing it
          // through an event on every handoff. Excess blocks can move,
          // and trim or allocation pressure drains the whole idle set.
          if (!entry.second.head->next) {
            validate(entry.first);
            continue;
          }
#endif
          source = &entry.second;
          break;
        }
    }
    if (auto* block = source->head) {
      join(*block, stream, target);
      source->head = block->next;
      block->next = nullptr;
      block->live = true;
      block->shared = shared;
      return block->ptr;
    }

    auto* data = pool.allocate_on_stream(bytes, stream, [this] { drain(); });
    try {
      blocks.emplace(data, Block{data, &bin, &target, stream, shared});
    } catch (...) {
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
      join(block, stream, (*block.bin)[stream]);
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

  // A failed record leaves the stream unsealed. A failed wait keeps
  // the recorded event. Never retry destruction of a consumed event.
  void finish_checkpoints(bool disposing) {
    for (auto& entry : checkpoints) validate(entry.first);
    detail::EventOps ops;
    for (auto& [stream, event] : checkpoints) {
      if (event) continue;
      auto next = ops.create();
      try {
        ops.record(next, stream);
      } catch (...) {
        (void)runtime::EventDestroy(next);
        throw;
      }
      event = next;
    }
    std::exception_ptr cleanup;
    while (!checkpoints.empty()) {
      auto it = checkpoints.begin();
      auto event = it->second;
      ops.wait(event);
      checkpoints.erase(it);
      try {
        ops.destroy(event);
      } catch (...) {
        if (!cleanup) cleanup = std::current_exception();
      }
    }
    if (cleanup) {
      if (!disposing) std::rethrow_exception(cleanup);
      std::fputs("MultiStreamMemoryPool event destruction failed\n", stderr);
    }
  }

  // A retirement after a failed drain requires a fresh checkpoint, even
  // when reusing the same address on the same stream.
  void drain(bool disposing = false) {
    RequireEager(pool.device());
    if (!checkpoints.empty()) finish_checkpoints(disposing);
    if (dirty && pool.device().type() != Device::Type::kCpu) {
      for (auto& entry : blocks) {
        auto& block = entry.second;
        if (block.live) continue;
        checkpoints.try_emplace(block.primary);
        for (auto reader : block.readers) checkpoints.try_emplace(reader);
      }
      dirty = false;
      finish_checkpoints(disposing);
    }
    for (auto& bin : bins) {
      for (auto& entry : bin.second) {
        auto& head = entry.second.head;
        while (head) {
          auto* ptr = head->ptr;
          pool.deallocate(ptr);
          head = head->next;
          blocks.erase(ptr);
        }
      }
    }
  }

  static void dispose(Cache* state) noexcept {
    try {
      auto device = state->pool.device();
      detail::DeviceScope guard(device.type(), device.index(), true);
      state->drain(true);
      if (!state->blocks.empty())
        throw std::logic_error("pool still has live allocations");
      delete state;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "MultiStreamMemoryPool retains resources: %s\n",
                   error.what());
    } catch (...) {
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
  std::lock_guard<std::mutex> lock(state_->cache->mutex);
  state_->cache->drain();
  state_->cache->pool.trim();
  if (state_->cache->blocks.empty()) state_->cache->bins.clear();
}

}  // namespace infini::rt
