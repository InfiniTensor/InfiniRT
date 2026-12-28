#pragma once

#include <infini/rt/memory_pool_types.h>

#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

#include "device_scope.h"
#include "event_ops.h"
#include "native_memory.h"
#include "pool_space.h"
#include "reclamation.h"

namespace infini::rt::detail {
class DirectRetirement;

// The node is allocated before Malloc. Neither deferral from an observer
// nor a failed cleanup needs a host allocation to preserve ownership.
struct DirectAllocation : ReclaimNode, PoolSpace::Allocation {
  Device device;
  runtime::GraphContext context;
  std::byte* data = nullptr;
  std::size_t physical_bytes = 0;
  std::shared_ptr<DirectRetirement> retirement;

  static std::unique_ptr<DirectAllocation> create(Device device,
                                                  runtime::GraphContext context,
                                                  std::size_t bytes) {
    auto block = std::make_unique<DirectAllocation>();
    block->device = device;
    block->context = context;
    block->physical_bytes = bytes;
    void* addr = nullptr;
    Check(runtime::AllocatePhysical(&addr, bytes), "direct allocation");
    block->data = static_cast<std::byte*>(addr);
    return block;
  }
};

// A deferred node keeps this state alive even if its completion queue
// disposes the last pool owner first. Nodes on the retry list hold no
// reference back to the list.
class DirectRetirement {
 public:
  // Under the pool index lock. An allocation only retains its retirement
  // owner after extraction, so the live table never owns itself.
  std::unordered_map<std::byte*, std::unique_ptr<DirectAllocation>> allocations;

  // Register before removing the block from the pool under its index lock.
  void begin() noexcept { ++pending_; }
  bool pending() const noexcept { return pending_.load() != 0; }

  static void submit(
      std::unique_ptr<DirectAllocation> block,
      const std::shared_ptr<DirectRetirement>& retirement) noexcept {
    block->retirement = retirement;
    auto* node = block.release();
    node->destroy = [](ReclaimNode* item) noexcept {
      auto* b = static_cast<DirectAllocation*>(item);
      auto owner = std::move(b->retirement);
      owner->finish(b);
    };
    if (!Reclaimer::Scope::defer(node, node->device, node->physical_bytes))
      node->destroy(node);
  }

  PoolFreeDiagnostics diagnostics() {
    std::lock_guard<std::mutex> lock(mutex_);
    return diagnostics_;
  }

  // Retry one snapshot. Failures are queued for a subsequent call.
  runtime::Error retry() noexcept {
    ReclaimNode* list;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      list = std::exchange(retry_, nullptr);
    }
    auto first = runtime::kSuccess;
    while (list) {
      auto* b = static_cast<DirectAllocation*>(list);
      list = b->next;
      auto status = finish(b);
      if (first == runtime::kSuccess) first = status;
    }
    return first;
  }

  ~DirectRetirement() {
    if (retry() != runtime::kSuccess)
      std::fputs("Direct pool retained memory after cleanup failure\n", stderr);
  }

 private:
  runtime::Error finish(DirectAllocation* b) noexcept {
    std::optional<PhysicalPhase> phase;
    if (b->device.type() != Device::Type::kCpu) phase.emplace();
    auto error = runtime::kSuccess;
    bool submitted = false;
    try {
      PoolCleanupScope guard(b->device, b->context);
      if (b->primary && b->device.type() != Device::Type::kCpu) {
        error = runtime::StreamSynchronize(b->primary);
        for (auto s : b->readers)
          if (error == runtime::kSuccess) error = runtime::StreamSynchronize(s);
      }
      if (error == runtime::kSuccess) {
        submitted = true;
        error = runtime::FreePhysical(b->data);
      }
    } catch (...) {
      error = static_cast<runtime::Error>(1);
    }
    if (error != runtime::kSuccess) {
      PhysicalPhase::report(error, b->physical_bytes);
      std::lock_guard<std::mutex> lock(mutex_);
      if (!submitted) {
        b->next = std::exchange(retry_, b);
        return error;
      }
      diagnostics_.last_error = error;
      ++diagnostics_.ambiguous_blocks;
      diagnostics_.ambiguous_bytes += b->physical_bytes;
    }
    delete b;
    --pending_;
    return runtime::kSuccess;
  }

  std::mutex mutex_;
  std::atomic<std::size_t> pending_{0};
  ReclaimNode* retry_ = nullptr;
  PoolFreeDiagnostics diagnostics_;
};
}  // namespace infini::rt::detail
