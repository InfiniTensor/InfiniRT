#pragma once
#include <algorithm>
#include <atomic>
#include <vector>

#include "event_ops.h"

namespace infini::rt::detail {
inline bool ReliableQuery(bool supported) {
#ifdef WITH_ASCEND
  // COMPLETE may precede visibility on a different stream.
  (void)supported;
  return false;
#else
  return supported;
#endif
}

// Scoped to one pool/context. An event is exclusively borrowed through
// record AND wait submission. Contending callers never wait for a slot.
class DependencyEvents {
 public:
  using Slot = std::atomic<runtime::Event>;
#if defined(WITH_ASCEND) || defined(WITH_NVIDIA)
  DependencyEvents() {
    for (auto& slot : idle_) std::atomic_init(&slot, runtime::Event{});
  }

  // CUDA and CANN (ACL_EVENT_SYNC) waits snapshot the latest record.
  // Re-record only after the wait has been submitted successfully.
  Slot* next() {
    return &idle_[cursor_.fetch_add(1, std::memory_order_relaxed) % count];
  }

  static runtime::Event create() {
#ifdef WITH_ASCEND
    runtime::Event event{};
    Check(runtime::EventCreateWithFlags(&event, ACL_EVENT_SYNC),
          "create stream dependency");
    return event;
#else
    return EventOps{}.create();
#endif
  }

  // Called by trim and final reclamation in the original context. Detach
  // first: a failed destruction must never make this handle reusable.
  runtime::Error clear() {
    auto result = runtime::kSuccess;
    for (auto& slot : idle_) {
      if (auto event = slot.exchange(nullptr)) {
        auto status = runtime::EventDestroy(event);
        if (result == runtime::kSuccess) result = status;
      }
    }
    return result;
  }

 private:
  // Immediate re-recording of one busy handle costs more than creating a
  // fresh event on 910B. A short rotation amortizes creation without that
  // penalty. Correctness does not depend on the rotation distance.
  static constexpr unsigned count = 8;
  std::atomic<unsigned> cursor_{0};
  Slot idle_[count]{};
#else
  Slot* next() { return nullptr; }
  static runtime::Event create() { return EventOps{}.create(); }
  runtime::Error clear() { return runtime::kSuccess; }
#endif
};

// Both streams belong to the selected device and have been checked for
// capture by the caller. A completed producer needs no event at all.
inline void OrderAfter(runtime::Stream target, runtime::Stream source,
                       bool can_query, DependencyEvents* events = nullptr) {
  if (source == target) return;
  if (ReliableQuery(can_query)) {
    auto status = runtime::StreamQuery(source);
    if (status == runtime::kSuccess) return;
    if (!runtime::IsEventNotReady(status))
      Check(status, "query producer stream");
  }
  EventOps ops;
  auto* slot = events ? events->next() : nullptr;
  auto event = slot ? slot->exchange(nullptr) : nullptr;
  if (!event) event = DependencyEvents::create();
  try {
    ops.record(event, source);
    Check(runtime::StreamWaitEvent(target, event, 0), "order dependent stream");
  } catch (...) {
    (void)runtime::EventDestroy(event);
    throw;
  }
  runtime::Event empty{};
  if (!slot || !slot->compare_exchange_strong(empty, event)) ops.destroy(event);
}

// The caller serializes access to a single block. Never publish a new
// reader or drop the previous ownership until every required wait succeeds.
struct StreamDependencies {
  using Stream = runtime::Stream;
  DependencyEvents events;

  template <class Validate>
  void join(Stream target, Stream primary, const std::vector<Stream>& readers,
            bool can_query, Validate validate) {
    if (primary != target) validate(primary);
    for (auto reader : readers)
      if (reader != target) validate(reader);
    OrderAfter(target, primary, can_query, &events);
    for (auto reader : readers) OrderAfter(target, reader, can_query, &events);
  }

  template <class Validate>
  void read(Stream target, Stream primary, std::vector<Stream>& readers,
            bool can_query, Validate validate) {
    if (target == primary ||
        std::find(readers.begin(), readers.end(), target) != readers.end())
      return;
    validate(primary);
    OrderAfter(target, primary, can_query, &events);
    readers.push_back(target);
  }
};
}  // namespace infini::rt::detail
