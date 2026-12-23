#include "reclamation.h"

#include <cstdio>
#include <utility>

#include "device_scope.h"

namespace infini::rt::detail {
Reclaimer::Scope::Scope(Reclaimer* target) noexcept
    : previous_(active_), target_(target) {
  if (previous_ && previous_->target_ == target) return;
  active_ = this;
}
Reclaimer::Scope::~Scope() {
  active_ = previous_;
  if (head_) target_->enqueue(head_, tail_);
}

bool Reclaimer::Scope::defer(ReclaimNode* node, Device device) noexcept {
  auto* scope = active_;
  if (!scope || !scope->target_ || device.type() == Device::Type::kCpu ||
      scope->target_->context_.device != device)
    return false;
  node->next = scope->head_;
  scope->head_ = node;
  if (!scope->tail_) scope->tail_ = node;
  return true;
}

void Reclaimer::enqueue(ReclaimNode* first, ReclaimNode* last) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  last->next = pending_;
  pending_ = first;
#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
  // Only move native cleanup to another thread if we can bind the exact
  // context. Otherwise the queue's drain is the safe reclamation boundary.
  if (!worker_.joinable() &&
      context_.scope == runtime::GraphContext::Scope::Native) {
    try {
      worker_ = std::thread(&Reclaimer::run, this);
    } catch (...) {
      // No new allocation is required to leave the list for drain.
    }
  }
#endif
  changed_.notify_all();
}

void Reclaimer::reclaim(ReclaimNode* head) noexcept {
  while (head) {
    auto* node = head;
    head = node->next;
    node->destroy(node);
  }
}

void Reclaimer::run() noexcept {
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    changed_.wait(lock, [&] { return pending_ || stopping_; });
    if (!pending_) return;
    auto* batch = std::exchange(pending_, nullptr);
    running_ = true;
    lock.unlock();
    try {
      PoolCleanupScope guard(context_.device, context_);
      reclaim(batch);
    } catch (...) {
      // The context may still be available on the owning thread.
      lock.lock();
      auto* tail = batch;
      while (tail->next) tail = tail->next;
      tail->next = pending_;
      pending_ = batch;
      stopping_ = true;
      running_ = false;
      changed_.notify_all();
      return;
    }
    lock.lock();
    running_ = false;
    changed_.notify_all();
  }
}

void Reclaimer::drain() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (worker_.joinable())
    changed_.wait(lock, [&] { return stopping_ || (!pending_ && !running_); });
  auto* batch = std::exchange(pending_, nullptr);
  lock.unlock();
  reclaim(batch);
}

Reclaimer::~Reclaimer() {
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
      changed_.notify_all();
    }
    worker_.join();
  }
  reclaim(pending_);
}
}  // namespace infini::rt::detail
