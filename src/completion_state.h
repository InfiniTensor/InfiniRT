#pragma once

#include <infini/rt/execution.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>

#include "reclamation.h"

namespace infini::rt {

namespace detail {
void ReportEventClose(const ExecutionContext&, runtime::Error) noexcept;
}

// A checkpoint never reuses its native event for another submission.
// Queue mutation is serialized separately from observation through handles.
struct Completion::State : detail::HandleNode,
                           std::enable_shared_from_this<State> {
  explicit State(const ExecutionContext& c) : ctx(c) {}
  ~State() noexcept;
  // A superseded replay can lose its last public reference before anyone
  // observes it. Its state must remain available as a native cleanup node.
  static Completion replay(const ExecutionContext&);
  static void dispose_replay(State*) noexcept;
  void prepare();
  void record();
  // Empty while pending. A value confirms completion even if cleanup failed.
  enum class Evidence { Event, CompletedStream };
  std::optional<runtime::Error> finish(bool block, bool collecting = false,
                                       Evidence = Evidence::Event);

  ExecutionContext ctx;
  runtime::Event event{}, consumed{};
  std::shared_ptr<State> keeper;
  static runtime::Error destroy(detail::HandleNode*) noexcept;
  // A blocking waiter serializes event access but must never obstruct
  // graph retirement. Only final publication takes both locks.
  std::mutex observer;
  std::mutex ownership;
  // A collector waits only until ownership and native cleanup have
  // been handed off. A delayed close can still publish a sticky error.
  std::thread::id publishing;
  std::condition_variable finalized;
  std::optional<runtime::Error> cleanup = runtime::kSuccess;
  // Eventless checkpoints are complete. An event-backed checkpoint can
  // publish success only after the actual close, which may be deferred.
  std::atomic<bool> succeeded{true};
  std::shared_ptr<detail::Reclaimer> reclaimer;
  std::shared_ptr<void> owner;
};

}  // namespace infini::rt
