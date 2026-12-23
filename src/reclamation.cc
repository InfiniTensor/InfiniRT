#include "reclamation.h"

#include <utility>

namespace infini::rt::detail {
thread_local Reclaimer* Reclaimer::Scope::active_ = nullptr;

Reclaimer::Scope::Scope(Reclaimer* target) noexcept
    : previous_(std::exchange(active_, target)) {}

Reclaimer::Scope::~Scope() { active_ = previous_; }

bool Reclaimer::Scope::defer(ReclaimNode* node, Device device) noexcept {
  if (!active_ || device.type() == Device::Type::kCpu) return false;
  std::lock_guard<std::mutex> lock(active_->mutex_);
  node->next = std::exchange(active_->pending_, node);
  return true;
}

void Reclaimer::drain() noexcept {
  ReclaimNode* batch;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    batch = std::exchange(pending_, nullptr);
  }
  // Never run native cleanup under the list lock or transfer nested
  // destruction to an unrelated queue that happens to be observing us.
  Scope boundary(nullptr);
  while (batch) {
    auto* node = batch;
    batch = node->next;
    node->destroy(node);
  }
}
}  // namespace infini::rt::detail
