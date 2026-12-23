#pragma once

#include <infini/rt.h>

#include <mutex>

namespace infini::rt::detail {

// Embedded in the allocation. The callback restores the resource's own
// device and native context, which need not be those of the observing queue.
struct ReclaimNode {
  ReclaimNode* next = nullptr;
  void (*destroy)(ReclaimNode*) noexcept = nullptr;
};

// A queue owns its confirmed finalizers independently of pending device work.
// No thread may start a synchronizing free merely because an event is ready:
// the free can serialize unrelated event destruction inside the SDK.
class Reclaimer {
 public:
  ~Reclaimer() { drain(); }
  void drain() noexcept;

  // A nested observation temporarily selects its own destination. Only
  // built-in finalizers opt in; arbitrary user ownership retires immediately.
  class Scope {
   public:
    explicit Scope(Reclaimer* target) noexcept;
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    static bool defer(ReclaimNode*, Device) noexcept;

   private:
    static thread_local Reclaimer* active_;
    Reclaimer* previous_;
  };

 private:
  std::mutex mutex_;
  ReclaimNode* pending_ = nullptr;
};
}  // namespace infini::rt::detail
