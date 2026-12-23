#pragma once

#include <infini/rt.h>

#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>

namespace infini::rt::detail {

// Only built-in, potentially blocking destruction goes through this path.
// The node is part of the allocation. Retiring it cannot allocate or fail.
struct ReclaimNode {
  ReclaimNode* next = nullptr;
  void (*destroy)(ReclaimNode*) noexcept = nullptr;
};

class Reclaimer {
 public:
  explicit Reclaimer(runtime::GraphContext context) : context_(context) {}
  ~Reclaimer();
  void drain();

  // Nesting matters when a deleter observes another completion. Accumulate
  // a whole collection before allowing a synchronous SDK free to start.
  class Scope {
   public:
    explicit Scope(Reclaimer* target) noexcept;
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    static bool defer(ReclaimNode*, Device) noexcept;

   private:
    inline static thread_local Scope* active_ = nullptr;
    Scope* previous_;
    Reclaimer* target_;
    ReclaimNode* head_ = nullptr;
    ReclaimNode* tail_ = nullptr;
  };

 private:
  void enqueue(ReclaimNode* first, ReclaimNode* last) noexcept;
  void run() noexcept;
  void reclaim(ReclaimNode*) noexcept;

  runtime::GraphContext context_;
  std::mutex mutex_;
  std::condition_variable changed_;
  ReclaimNode* pending_ = nullptr;
  bool stopping_ = false, running_ = false;
  std::thread worker_;
};
}  // namespace infini::rt::detail
