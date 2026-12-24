#pragma once

#include <infini/rt/memory_pool_types.h>

#include <memory>
#include <mutex>
#include <utility>

#include "reclamation.h"

namespace infini::rt::detail {
// A failed final fence must not make private segments reusable. Each policy
// has its own retry list. Neither registration nor a retry takes an Arena
// budget lock. Embed links before dispatch so failed cleanup never allocates.
template <class Cache>
class PrivatePoolRetirement {
  struct Queue {
    std::mutex mutex;
    Cache* head = nullptr;
  };
  static std::shared_ptr<Queue> queue(MemoryPoolPolicy policy) {
    if (policy == MemoryPoolPolicy::OnDemand) {
      static auto pending = std::make_shared<Queue>();
      return pending;
    }
    if (policy == MemoryPoolPolicy::Direct) {
      static auto pending = std::make_shared<Queue>();
      return pending;
    }
    throw std::invalid_argument("not a private pool policy");
  }
  std::shared_ptr<Queue> queue_;
  Cache* next_ = nullptr;

 public:
  void bind(MemoryPoolPolicy policy) { queue_ = queue(policy); }
  void retain(Cache* cache) noexcept {
    std::lock_guard<std::mutex> lock(queue_->mutex);
    next_ = std::exchange(queue_->head, cache);
  }
  static runtime::Error retry(Device d, void* context,
                              MemoryPoolPolicy policy) {
    auto pending = queue(policy);
    Cache* batch = nullptr;
    {
      std::lock_guard<std::mutex> lock(pending->mutex);
      auto** link = &pending->head;
      while (*link) {
        auto* item = *link;
        auto& next = item->private_retirement.next_;
        if (item->device_ != d || item->context.context != context) {
          link = &next;
          continue;
        }
        *link = next;
        next = std::exchange(batch, item);
      }
    }
    if (!batch) return runtime::kSuccess;
    PhysicalPhase phase;
    while (batch) {
      auto* item = batch;
      batch = std::exchange(item->private_retirement.next_, nullptr);
      Cache::reclaim(item);
    }
    return phase.result().status;
  }
};
}  // namespace infini::rt::detail
