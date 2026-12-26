#pragma once

#include <infini/rt.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>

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

// No SDK operation that can serialize behind a free belongs on the
// observation path unless admission succeeds. Never retain this permit
// while invoking logical owners.
class SdkPhase {
 public:
  SdkPhase() noexcept;
  ~SdkPhase();
  SdkPhase(const SdkPhase&) = delete;
  SdkPhase& operator=(const SdkPhase&) = delete;
  bool active = false;

 private:
  bool registered = false;
};

struct CleanupResult {
  runtime::Error status = runtime::kSuccess;
  std::size_t failures = 0, bytes = 0;
};

class PhysicalPhase {
 public:
  PhysicalPhase();
  ~PhysicalPhase();
  PhysicalPhase(const PhysicalPhase&) = delete;
  PhysicalPhase& operator=(const PhysicalPhase&) = delete;
  static void report(runtime::Error, std::size_t bytes) noexcept;
  CleanupResult result() const noexcept { return result_; }

 private:
  static thread_local PhysicalPhase* current_;
  PhysicalPhase* previous_;
  CleanupResult result_;
};

// A graph has no destination queue before transfer. Bound the SDK handles
// it can retain while physical frees delay native cleanup.
struct ReplayBacklogFull : std::runtime_error {
  static constexpr std::size_t limit = 256;
  ReplayBacklogFull()
      : std::runtime_error(
            "replay cleanup backlog full, retry after reclamation") {}
};

class Reclaimer {
 public:
  explicit Reclaimer(Device);
  ~Reclaimer();
  void handoff(const std::shared_ptr<Reclaimer>& destination) noexcept;
  runtime::Error retire_unobserved(HandleNode*) noexcept;
  CleanupResult drain() noexcept;
  bool has_handles() const noexcept { return has_handles_.load(); }
  runtime::Error collect_handles(bool wait) noexcept;
  void check_replay_capacity() const {
    if (pending_count_.load() >= ReplayBacklogFull::limit)
      throw ReplayBacklogFull{};
  }
  void check_pressure(std::size_t batches, std::size_t bytes) const;

  // Take only an allocation whose final logical owner has gone away.
  static ReadyStorage* take(const runtime::GraphContext&, std::size_t) noexcept;
  // Only pre-dispatch failures are eligible. Retry one snapshot, leaving
  // any new failures for a later maintenance boundary in the same context.
  static void postpone(ReadyStorage*) noexcept;
  static runtime::Error retry_storage();

  class Scope {
   public:
    explicit Scope(Reclaimer* target) noexcept;
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    static bool defer(ReclaimNode*, Device, std::size_t bytes) noexcept;
    static bool cache(ReadyStorage*) noexcept;
    static bool completed(const runtime::GraphContext& context) noexcept {
      return active_ && active_->context_.matches(context);
    }
    // Inline cleanup is covered by the caller's reference. Pin only when
    // the node will outlive this call, before publishing it to the queue.
    using Pin = void (*)(HandleNode*) noexcept;
    static runtime::Error retire(HandleNode*, Pin = nullptr) noexcept;
    static void retire_graph(HandleNode*) noexcept;

   private:
    static thread_local Reclaimer* active_;
    Reclaimer* previous_;
  };

 private:
  void enqueue_handle(HandleNode*) noexcept;
  const Device device_;
  const runtime::GraphContext context_;
  std::mutex mutex_;
  std::shared_ptr<Reclaimer> successor_;
  std::size_t deferred_bytes_ = 0;
  std::atomic<bool> has_handles_{false};
  // A graph may close in a completion observer, outside a queue call.
  std::atomic<runtime::Error> graph_error_{runtime::kSuccess};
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
