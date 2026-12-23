#include <infini/rt/device_guard.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <cstdio>
#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

#include "capture_scope.h"
#include "completion_queue.h"
#include "event_ops.h"
#include "explicit_stream.h"

namespace infini::rt {
namespace {

using detail::EventOps;

void RequireEager(Device device) {
  if (device.type() != Device::Type::kCpu && detail::managed_capture_active())
    throw std::logic_error("eager pool operation during managed capture");
}

}  // namespace

struct MultiStreamMemoryPool::State {
  struct Block {
    explicit Block(State& state) : owner(state) {}

    ~Block() noexcept {
      if (!data) return;
      try {
        owner.pool.deallocate(data);
      } catch (...) {
        if (!owner.recycle_failure)
          owner.recycle_failure = std::current_exception();
      }
    }

    State& owner;

    std::byte* data = nullptr;

    std::set<runtime::Stream> streams;
  };

  explicit State(Device device)
      : pool(device, ReusableMemoryPool::Growth::Synchronous) {
    if (device.type() != Device::Type::kCpu) {
      DeviceGuard guard(device.type(), device.index(), true);
      query_capture = runtime::GetExtensionCapabilities().capture_query;
    }
  }

  void require_eager(runtime::Stream stream) const {
    if (!query_capture) return;
    runtime::CaptureState capture;
    detail::Check(runtime::StreamGetCaptureState(stream, &capture),
                  "query pool consumer capture");
    if (capture != runtime::CaptureState::Detached)
      throw std::logic_error("eager pool stream is being captured");
  }

  enum class Collection { Periodic, Poll, Drain, Dispose };

  void collect(Collection mode = Collection::Periodic) {
    RequireEager(pool.device());
    if (recycle_failure) std::rethrow_exception(recycle_failure);
    const bool wait = mode == Collection::Drain || mode == Collection::Dispose;
    try {
      completion.collect(wait, mode == Collection::Poll,
                         [this](runtime::Stream s) { require_eager(s); });
    } catch (...) {
      // Only event destruction can fail after all fences were observed.
      // Let the backing pool free its blocks and internal stream in that case.
      if (mode != Collection::Dispose || !completion.drained() ||
          recycle_failure)
        throw;
      std::fputs("MultiStreamMemoryPool event destruction failed\n", stderr);
    }
    if (recycle_failure) std::rethrow_exception(recycle_failure);
  }

  ReusableMemoryPool pool;
  bool query_capture = false;

  std::mutex mutex;

  std::exception_ptr recycle_failure;

  std::map<std::byte*, std::shared_ptr<Block>> live;

  detail::CompletionQueue<runtime::Stream, runtime::Event,
                          std::shared_ptr<Block>, EventOps>
      completion;
};

MultiStreamMemoryPool::MultiStreamMemoryPool(Device device)
    : state_(std::make_unique<State>(device)) {}

MultiStreamMemoryPool::~MultiStreamMemoryPool() noexcept {
  try {
    if (!state_->live.empty())
      throw std::logic_error("pool still has live allocations");
    auto device = state_->pool.device();
    DeviceGuard guard(device.type(), device.index(), true);
    state_->collect(State::Collection::Dispose);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "MultiStreamMemoryPool retains resources: %s\n",
                 error.what());
    (void)state_.release();
  } catch (...) {
    std::fputs(
        "MultiStreamMemoryPool retains resources after cleanup failure\n",
        stderr);
    (void)state_.release();
  }
}

std::byte* MultiStreamMemoryPool::allocate(std::size_t bytes,
                                           runtime::Stream stream) {
  if (bytes == 0) return nullptr;
  auto device = state_->pool.device();
  detail::RequireExplicitStream(device, stream);
  DeviceGuard guard(device.type(), device.index(), true);
  std::lock_guard<std::mutex> lock(state_->mutex);
  auto block = std::make_shared<State::Block>(*state_);
  block->streams.insert(stream);
  state_->collect();
  if (!state_->completion.empty()) {
    state_->require_eager(stream);
    block->data = state_->pool.try_allocate_cached_(bytes);
    // Poll on a cache miss, even between periodic collections. Never wait
    // here: an incomplete consumer must keep its block until completion.
    if (!block->data) state_->collect(State::Collection::Poll);
  }
  if (!block->data)
    block->data = state_->pool.allocate_on_stream(
        bytes, stream, [&] { state_->collect(State::Collection::Drain); });
  state_->live.emplace(block->data, block);
  return block->data;
}

void MultiStreamMemoryPool::record_use(std::byte* ptr, runtime::Stream stream) {
  if (!ptr) return;
  RequireEager(state_->pool.device());
  detail::RequireExplicitStream(state_->pool.device(), stream);
  std::lock_guard<std::mutex> lock(state_->mutex);
  auto it = state_->live.find(ptr);
  if (it == state_->live.end())
    throw std::invalid_argument("allocation is not live in this pool");
  it->second->streams.insert(stream);
}

void MultiStreamMemoryPool::release(std::byte* ptr) {
  if (!ptr) return;
  RequireEager(state_->pool.device());
  std::lock_guard<std::mutex> lock(state_->mutex);
  auto it = state_->live.find(ptr);
  if (it == state_->live.end())
    throw std::invalid_argument("allocation is not live in this pool");
  const auto& block = it->second;
  if (state_->pool.device().type() == Device::Type::kCpu) {
    // CPU work is synchronous. Recycling needs neither a fence nor a tick.
    state_->pool.deallocate(ptr);
    block->data = nullptr;
    state_->live.erase(it);
    return;
  }
  // Retain the live owner if inserting a retirement fails partway through.
  // Repeating a successful insertion only adds another reference to the block.
  for (auto stream : block->streams) state_->completion.retire(stream, block);
  state_->live.erase(it);
}

void MultiStreamMemoryPool::trim() {
  auto device = state_->pool.device();
  DeviceGuard guard(device.type(), device.index(), true);
  std::lock_guard<std::mutex> lock(state_->mutex);
  state_->collect(State::Collection::Drain);
  state_->pool.trim();
}

}  // namespace infini::rt
