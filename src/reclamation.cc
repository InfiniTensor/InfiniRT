#include "reclamation.h"

#include <array>
#include <condition_variable>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <utility>

#include "capture_scope.h"
#include "device_scope.h"
#include "event_ops.h"
#include "extension_capabilities.h"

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

// Failed releases are rare. Keep the normal path to one atomic load and
// use existing node links so even a destructor under host OOM can publish.
std::mutex retry_mutex;
std::atomic<bool> has_retries{false};
ReclaimNode* retries = nullptr;

// Keep unrelated device ordinals off the same lock on a multi-card host.
// Give independent locks separate cache lines on common hosts. Sixteen
// stripes cover typical single-node device counts with no dynamic allocation.
// Collisions only share a list. Device and native context still have to match.
struct alignas(64) StorageIndex {
  std::mutex mutex;
  Reclaimer* available = nullptr;
};

StorageIndex& storage_index(Device device) noexcept {
  static std::array<StorageIndex, 16> indexes;
  return indexes[static_cast<unsigned>(device.index()) % indexes.size()];
}
}  // namespace

thread_local PhysicalPhase* PhysicalPhase::current_ = nullptr;

PhysicalPhase::PhysicalPhase() : previous_(current_) {
  if (!previous_) {
    ++freeing;
    std::unique_lock<std::mutex> lock(admission);
    idle.wait(lock, [] { return !closing.load(); });
    current_ = this;
  }
}

PhysicalPhase::~PhysicalPhase() {
  if (!previous_) {
    current_ = nullptr;
    --freeing;
  }
}

void PhysicalPhase::report(runtime::Error status, std::size_t bytes) noexcept {
  if (!current_ || status == runtime::kSuccess) return;
  auto& result = current_->result_;
  if (!result.failures++) result.status = status;
  result.bytes += bytes;
}

SdkPhase::SdkPhase() noexcept {
  if (freeing.load()) return;
  ++closing;
  registered = true;
  active = !freeing.load();
}
SdkPhase::~SdkPhase() {
  if (registered && --closing == 0 && freeing.load()) {
    std::lock_guard<std::mutex> lock(admission);
    idle.notify_all();
  }
}

Reclaimer::Reclaimer(Device d)
    : device_(d), context_(runtime::AllocationContext(d)) {}

thread_local Reclaimer* Reclaimer::Scope::active_ = nullptr;

Reclaimer::Scope::Scope(Reclaimer* target) noexcept
    : previous_(std::exchange(active_, target)) {}

Reclaimer::Scope::~Scope() { active_ = previous_; }

bool Reclaimer::Scope::defer(ReclaimNode* node, Device device,
                             std::size_t bytes) noexcept {
  if (CaptureScope::defer(node)) return true;
  if (!active_ || device.type() == Device::Type::kCpu) return false;
  std::lock_guard<std::mutex> lock(active_->mutex_);
  node->next = std::exchange(active_->pending_, node);
  active_->deferred_bytes_ += bytes;
  active_->pending_bytes_ += bytes;
  ++active_->pending_count_;
  return true;
}

void Reclaimer::postpone(ReadyStorage* node) noexcept {
  std::lock_guard<std::mutex> lock(retry_mutex);
  node->next = std::exchange(retries, node);
  has_retries = true;
}

runtime::Error Reclaimer::retry_storage() {
  if (!has_retries.load() || managed_capture_active()) return runtime::kSuccess;
  int index = -1;
  Check(runtime::GetDevice(&index), "get storage retry device");
  auto current = runtime::AllocationContext(Device(runtime_device_type(), index));
  ReclaimNode* batch = nullptr;
  {
    std::lock_guard<std::mutex> lock(retry_mutex);
    auto** link = &retries;
    while (*link) {
      auto* item = static_cast<ReadyStorage*>(*link);
      const auto& owner = item->context;
      if (owner.device != current.device ||
          (owner.valid() && !owner.matches(current))) {
        link = &item->next;
        continue;
      }
      *link = item->next;
      item->next = std::exchange(batch, item);
    }
    has_retries = retries != nullptr;
  }
  if (!batch) return runtime::kSuccess;
  PhysicalPhase phase;
  while (batch) {
    auto* item = batch;
    batch = item->next;
    item->destroy(item);
  }
  return phase.result().status;
}

bool Reclaimer::Scope::cache(ReadyStorage* node) noexcept {
  if (!active_ || node->context.device.type() == Device::Type::kCpu)
    return false;
  auto* q = active_;
  // An opaque owner can indirectly drop storage on a peer device. Retire it
  // on its original device without linking a queue into a second index.
  if (!completed(node->context))
    return defer(node, node->context.device, node->capacity);
  auto& index = storage_index(q->device_);
  std::lock_guard<std::mutex> lock(index.mutex);
  auto& available = index.available;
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
  auto& index = storage_index(context.device);
  std::lock_guard<std::mutex> lock(index.mutex);
  for (auto* q = index.available; q; q = q->next_) {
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

void Reclaimer::Scope::retire_graph(HandleNode* node) noexcept {
  const auto status = retire(node);
  if (status == runtime::kSuccess) return;
  if (!active_) {
    std::fputs("InfiniRT graph destruction failed\n", stderr);
    return;
  }
  auto expected = runtime::kSuccess;
  active_->graph_error_.compare_exchange_strong(expected, status);
}

runtime::Error Reclaimer::submit_handle(HandleNode* node) noexcept {
  SdkPhase phase;
  if (phase.active) return node->close(node);
  enqueue_handle(node);
  return runtime::kSuccess;
}

runtime::Error Reclaimer::retire_unobserved(HandleNode* node) noexcept {
  SdkPhase phase;
  if (phase.active) {
    try {
      PoolCleanupScope guard(device_, context_);
      return node->close(node);
    } catch (...) {
      // Preserve the handle for collection on its original device.
    }
  }
  enqueue_handle(node);
  return runtime::kSuccess;
}

void Reclaimer::enqueue_handle(HandleNode* node) noexcept {
  std::shared_ptr<Reclaimer> destination;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!successor_) {
      node->next = std::exchange(handles_, node);
      ++pending_count_;
      has_handles_ = true;
      return;
    }
    destination = successor_;
  }
  destination->enqueue_handle(node);
}

// A replay handle may be observed long after the graph has been transferred.
// Move the backlog and redirect racing publications under the same lock.
void Reclaimer::handoff(
    const std::shared_ptr<Reclaimer>& destination) noexcept {
  std::scoped_lock lock(mutex_, destination->mutex_);
  successor_ = destination;
  while (handles_) {
    auto* node = handles_;
    handles_ = node->next;
    --pending_count_;
    node->next = std::exchange(destination->handles_, node);
    ++destination->pending_count_;
    destination->has_handles_ = true;
  }
  has_handles_ = false;
}

runtime::Error Reclaimer::collect_handles(bool wait) noexcept {
  if (!has_handles()) {
    if (graph_error_.load() == runtime::kSuccess) return runtime::kSuccess;
    return graph_error_.exchange(runtime::kSuccess);
  }
  SdkPhase phase;
  if (!phase.active && !wait) return runtime::kSuccess;
  std::optional<PoolCleanupScope> guard;
  try {
    guard.emplace(device_, context_);
  } catch (...) {
    return static_cast<runtime::Error>(1);
  }
  HandleNode* list;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    list = std::exchange(handles_, nullptr);
    has_handles_ = false;
  }
  auto first = graph_error_.exchange(runtime::kSuccess);
  while (list) {
    auto* item = list;
    list = item->next;
    --pending_count_;
    auto status = item->close(item);
    if (first == runtime::kSuccess) first = status;
  }
  return first;
}

Reclaimer::~Reclaimer() {
  if (drain().failures)
    std::fputs("InfiniRT cleanup failed during destruction\n", stderr);
}

CleanupResult Reclaimer::drain() noexcept {
  Scope boundary(nullptr);
  const auto close = collect_handles(true);
  const CleanupResult result{
      close, static_cast<std::size_t>(close != runtime::kSuccess), 0};
  // Both storage lists charge each published node. The last cache hit
  // unlinks the queue before dropping its charge. Avoid both mutexes when
  // there is no storage to detach, even after a failed handle close.
  if (!pending_count_.load()) return result;
  ReclaimNode* batch;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    batch = std::exchange(pending_, nullptr);
    pending_bytes_ -= std::exchange(deferred_bytes_, 0);
  }
  ReclaimNode* blocks;
  {
    std::lock_guard<std::mutex> lock(storage_index(device_).mutex);
    blocks = std::exchange(ready_, nullptr);
    if (blocks) unlink();
  }
  if (!batch && !blocks) return result;
  PhysicalPhase phase;
  PhysicalPhase::report(close, 0);
  for (auto* list : {batch, blocks}) {
    const bool cached = list == blocks;
    while (list) {
      auto* node = list;
      list = node->next;
      if (cached) pending_bytes_ -= static_cast<ReadyStorage*>(node)->capacity;
      --pending_count_;
      node->destroy(node);
    }
  }
  return phase.result();
}
}  // namespace infini::rt::detail
