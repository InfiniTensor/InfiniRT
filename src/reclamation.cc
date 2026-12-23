#include "reclamation.h"

#include <condition_variable>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace infini::rt::detail {
namespace {
// A synchronous SDK free can block event and graph destruction even on
// unrelated streams. Admit concurrent native closes or concurrent frees,
// never both on the observation path. Only physical reclamation waits for
// admission. Observers that cannot enter leave the handle with their queue and
// return.
std::atomic<unsigned> freeing{0}, closing{0};
std::mutex admission;
std::condition_variable idle;

struct PhysicalPhase {
  PhysicalPhase() {
    ++freeing;
    std::unique_lock<std::mutex> lock(admission);
    idle.wait(lock, [] { return !closing.load(); });
  }
  ~PhysicalPhase() { --freeing; }
};

struct HandlePhase {
  HandlePhase() {
    if (freeing.load()) return;
    ++closing;
    registered = true;
    active = !freeing.load();
  }
  ~HandlePhase() {
    if (registered && --closing == 0 && freeing.load()) {
      std::lock_guard<std::mutex> lock(admission);
      idle.notify_all();
    }
  }
  bool active = false;
  bool registered = false;
};

std::mutex index_mutex;
Reclaimer* available = nullptr;
}  // namespace

thread_local Reclaimer* Reclaimer::Scope::active_ = nullptr;

Reclaimer::Scope::Scope(Reclaimer* target) noexcept
    : previous_(std::exchange(active_, target)) {}

Reclaimer::Scope::~Scope() { active_ = previous_; }

bool Reclaimer::Scope::defer(ReclaimNode* node, Device device) noexcept {
  if (!active_ || device.type() == Device::Type::kCpu) return false;
  std::lock_guard<std::mutex> lock(active_->mutex_);
  node->next = std::exchange(active_->pending_, node);
  ++active_->pending_count_;
  return true;
}

bool Reclaimer::Scope::cache(ReadyStorage* node) noexcept {
  if (!active_ || node->context.device.type() == Device::Type::kCpu)
    return false;
  auto* q = active_;
  std::lock_guard<std::mutex> lock(index_mutex);
  if (!q->ready_) {
    q->next_ = std::exchange(available, q);
    if (q->next_) q->next_->link_ = &q->next_;
    q->link_ = &available;
  }
  node->next = std::exchange(q->ready_, node);
  q->pending_bytes_ += node->capacity;
  ++q->pending_count_;
  return true;
}

void Reclaimer::unlink() noexcept {
  *link_ = next_;
  if (next_) next_->link_ = link_;
  link_ = nullptr;
  next_ = nullptr;
}

ReadyStorage* Reclaimer::take(const runtime::GraphContext& context,
                              std::size_t bytes) noexcept {
  if (!context.valid()) return nullptr;
  std::lock_guard<std::mutex> lock(index_mutex);
  for (auto* q = available; q; q = q->next_) {
    ReclaimNode* previous = nullptr;
    for (auto* p = q->ready_; p;
         previous = p, p = static_cast<ReadyStorage*>(p->next)) {
      if (p->capacity != bytes || !p->context.matches(context)) continue;
      if (previous)
        previous->next = p->next;
      else
        q->ready_ = static_cast<ReadyStorage*>(p->next);
      if (!q->ready_) q->unlink();
      p->next = nullptr;
      q->pending_bytes_ -= bytes;
      --q->pending_count_;
      return p;
    }
  }
  return nullptr;
}

void Reclaimer::check_pressure(std::size_t batches, std::size_t bytes) const {
  if (pending_count_.load() > batches || pending_bytes_.load() > bytes)
    throw std::runtime_error(
        "retirement limit exceeded, drain the queue at a safe boundary");
}

runtime::Error Reclaimer::Scope::retire(HandleNode* node) noexcept {
  if (!active_) return node->close(node);
  return active_->submit_handle(node);
}

runtime::Error Reclaimer::submit_handle(HandleNode* node) noexcept {
  HandlePhase phase;
  if (phase.active) return node->close(node);
  std::lock_guard<std::mutex> lock(mutex_);
  node->next = std::exchange(handles_, node);
  ++pending_count_;
  has_handles_ = true;
  return runtime::kSuccess;
}

runtime::Error Reclaimer::collect_handles(bool wait) noexcept {
  if (!has_handles()) return runtime::kSuccess;
  HandlePhase phase;
  if (!phase.active && !wait) return runtime::kSuccess;
  HandleNode* list;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    list = std::exchange(handles_, nullptr);
    has_handles_ = false;
  }
  auto first = runtime::kSuccess;
  while (list) {
    auto* item = list;
    list = item->next;
    --pending_count_;
    auto status = item->close(item);
    if (first == runtime::kSuccess) first = status;
  }
  return first;
}

Reclaimer::~Reclaimer() { drain(); }

void Reclaimer::drain() noexcept {
  Scope boundary(nullptr);
  if (collect_handles(true) != runtime::kSuccess)
    std::fputs("InfiniRT handle cleanup failed\n", stderr);
  ReclaimNode* batch;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    batch = std::exchange(pending_, nullptr);
  }
  ReclaimNode* blocks;
  {
    std::lock_guard<std::mutex> lock(index_mutex);
    blocks = std::exchange(ready_, nullptr);
    if (blocks) unlink();
    pending_bytes_ = 0;
  }
  if (!batch && !blocks) return;
  PhysicalPhase phase;
  for (auto* list : {batch, blocks}) {
    while (list) {
      auto* node = list;
      list = node->next;
      --pending_count_;
      node->destroy(node);
    }
  }
}
}  // namespace infini::rt::detail
