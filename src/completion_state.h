#pragma once

#include <infini/rt/execution.h>

#include <mutex>
#include <optional>

#include "reclamation.h"

namespace infini::rt {

// A checkpoint never reuses its native event for another submission.
// Queue mutation is serialized separately from observation through handles.
struct Completion::State {
  explicit State(const ExecutionContext& c) : ctx(c) {}
  ~State() noexcept;
  void prepare();
  void record();
  // Empty while pending. A value confirms completion even if cleanup failed.
  std::optional<runtime::Error> finish(bool block);

  ExecutionContext ctx;
  runtime::Event event{};
  // A blocking waiter serializes event access but must never obstruct
  // graph retirement. Only final publication takes both locks.
  std::mutex observer;
  std::mutex ownership;
  runtime::Error cleanup = runtime::kSuccess;
  std::shared_ptr<detail::Reclaimer> reclaimer;
  std::shared_ptr<void> owner;
};

}  // namespace infini::rt
