#pragma once
#include <algorithm>
#include <atomic>
#include <vector>

#include "event_ops.h"

namespace infini::rt::detail {
using DependencyBackend = runtime::generated_detail::DefaultErrorRuntime;

inline bool ReliableQuery(bool supported) {
  return DependencyBackend::kStreamQueryIsFence && supported;
}

// An event is exclusively borrowed through record AND wait submission.
// Only backends whose waits snapshot the record can recycle an event.
template <unsigned Count>
class DependencyCache {
 public:
  using Slot = std::atomic<runtime::Event>;
  DependencyCache() {
    for (auto& slot : idle_) std::atomic_init(&slot, runtime::Event{});
  }
  Slot* next() {
    return &idle_[cursor_.fetch_add(1, std::memory_order_relaxed) % Count];
  }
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
  std::atomic<unsigned> cursor_{0};
  Slot idle_[Count]{};
};

template <>
class DependencyCache<0> {
 public:
  std::atomic<runtime::Event>* next() { return nullptr; }
  runtime::Error clear() { return runtime::kSuccess; }
};

class DependencyEvents
    : public DependencyCache<DependencyBackend::kDependencyEventSlots> {
 public:
  static runtime::Event create() {
    constexpr auto flags = DependencyBackend::kDependencyEventFlags;
    if constexpr (!flags) return EventOps{}.create();
    runtime::Event event{};
    Check(runtime::EventCreateWithFlags(&event, flags),
          "create stream dependency");
    return event;
  }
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
