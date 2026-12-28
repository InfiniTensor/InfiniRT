#pragma once

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace infini::rt {

// One long-lived compute thread and its physical slot in the host inventory.
struct AffinityWorker {
  int tid;
  std::size_t slot;
};

// A controller owns this scope from worker initialization to shutdown.
// Workers must stay alive and idle during transitions. Do not share a worker
// between scopes or change its scheduling policy concurrently.
class WorkerAffinity {
 public:
  enum class Policy { kInherit, kPartition, kUnknown };
  enum class State {
    kUnavailable,
    kSampling,
    kSelected,
    kCached,
    kRestoreFailed
  };

  static constexpr std::size_t kSamples = 8;

  // Supply a stable workload signature and the whole host's slot-to-NUMA map
  // in physical order. The budget counts existing comparable warmup samples.
  WorkerAffinity(const std::vector<AffinityWorker>& workers,
                 const std::vector<int>& slot_nodes,
                 const std::string& workload, std::size_t warmup_budget);

  ~WorkerAffinity();

  WorkerAffinity(const WorkerAffinity&) = delete;
  WorkerAffinity& operator=(const WorkerAffinity&) = delete;

  State state() const noexcept { return state_; }

  Policy policy() const noexcept { return policy_; }

  // Call after each naturally completed warmup, outside the timed interval.
  // Stop once state() is no longer kSampling.
  void Observe(std::chrono::nanoseconds elapsed);

  // Restore the original masks if warmup ends early. Does not cache a guess.
  void Finish() noexcept;

  // End the scope early. False indicates that a mask could not be restored.
  bool Restore() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  State state_ = State::kUnavailable;
  Policy policy_ = Policy::kInherit;
};

}  // namespace infini::rt
