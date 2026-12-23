#pragma once

#include <infini/rt.h>

#include <atomic>
#include <mutex>

namespace infini::rt::detail {
// Both lists use embedded links. Observation never allocates a work item.
struct ReclaimNode {
  ReclaimNode* next = nullptr;
  void (*destroy)(ReclaimNode*) noexcept = nullptr;
};

struct HandleNode {
  HandleNode* next = nullptr;
  runtime::Error (*close)(HandleNode*) noexcept = nullptr;
};

struct ReadyStorage : ReclaimNode {
  runtime::GraphContext context;
  void* address = nullptr;
  std::size_t capacity = 0;
};

class Reclaimer {
 public:
  ~Reclaimer();
  void drain() noexcept;
  bool has_handles() const noexcept { return has_handles_.load(); }
  runtime::Error collect_handles(bool wait) noexcept;
  void check_pressure(std::size_t batches, std::size_t bytes) const;

  // Take only an allocation whose final logical owner has gone away.
  static ReadyStorage* take(const runtime::GraphContext&, std::size_t) noexcept;

  class Scope {
   public:
    explicit Scope(Reclaimer* target) noexcept;
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    static bool defer(ReclaimNode*, Device) noexcept;
    static bool cache(ReadyStorage*) noexcept;
    static runtime::Error retire(HandleNode*) noexcept;

   private:
    static thread_local Reclaimer* active_;
    Reclaimer* previous_;
  };

 private:
  runtime::Error submit_handle(HandleNode*) noexcept;
  std::mutex mutex_;
  std::atomic<bool> has_handles_{false};
  ReclaimNode* pending_ = nullptr;
  HandleNode* handles_ = nullptr;
  std::atomic<std::size_t> pending_count_{0};
  std::atomic<std::size_t> pending_bytes_{0};

  // Non-owning index of queues with reusable blocks. The index lock also
  // protects detachment during drain. No SDK call runs under this lock.
  ReadyStorage* ready_ = nullptr;
  Reclaimer* next_ = nullptr;
  Reclaimer** link_ = nullptr;
  void unlink() noexcept;
};
}  // namespace infini::rt::detail
