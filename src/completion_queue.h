#ifndef INFINI_RT_COMPLETION_QUEUE_H_
#define INFINI_RT_COMPLETION_QUEUE_H_

#include <deque>
#include <exception>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace infini::rt::detail {

// A checkpoint covers all retirements preceding its record on the same stream.
// The caller serializes access and selects the owning device.
template <class Stream, class Event, class Resource, class Ops>
class CompletionQueue {
 public:
  explicit CompletionQueue(Ops ops = Ops{}) : ops_(std::move(ops)) {}

  void retire(Stream stream, const Resource& resource) {
    check();
    lanes_[stream].open.push_back(resource);
    pending_ = true;
  }

  void check() const {
    if (failure_) std::rethrow_exception(failure_);
  }

  // Quarantined owners cannot make progress but prevent a full drain.
  bool empty() const { return failure_ ? !has_sealed() : !pending_; }
  bool has_sealed() const noexcept {
    for (const auto& item : lanes_)
      if (!item.second.sealed.empty()) return true;
    return false;
  }
  bool drained() const noexcept {
    return lanes_.empty() && reusable_.empty() && !failure_;
  }

  void collect(bool wait = false, bool force = false) {
    collect(wait, force, [](Stream) {});
  }

  template <class Validate>
  void collect(bool wait, bool force, Validate validate) {
    try {
      collect_known(wait, force, validate);
      if (wait) close_events();
    } catch (...) {
      check();
      throw;
    }
    check();
  }

  void collect_known(bool wait, bool force = false) {
    collect_known(wait, force, [](Stream) {});
  }

  // Let the outer queue progress independent completions before reporting
  // a sticky marker failure. Observation errors still interrupt a wait.
  template <class Validate>
  void collect_known(bool wait, bool force, Validate validate) {
    if (!wait && !force && !failure_ && ++ticks_ % 16 != 0) return;
    // Preflight every affected lane before recording or querying any event.
    // A temporarily captured stream can be retried after capture ends.
    for (const auto& [stream, lane] : lanes_)
      if (!lane.open.empty() || !lane.sealed.empty()) validate(stream);
    bool pending = false;
    for (auto& [stream, lane] : lanes_) {
      if (!failure_ && !lane.open.empty()) {
        const auto previous = lane.sealed.size();
        bool acquired = false;
        try {
          auto& batch = lane.sealed.emplace_back();
          if (reusable_.empty()) {
            batch.event = ops_.create();
          } else {
            batch.event = reusable_.back();
            reusable_.pop_back();
          }
          acquired = true;
          ops_.record(batch.event, stream);
          batch.resources.swap(lane.open);
        } catch (...) {
          // Keep the open owners quarantined. Only successful records
          // belong to the FIFO, even when creation or allocation failed.
          failure_ = std::current_exception();
          if (acquired) unrecorded_ = lane.sealed.back().event;
          if (lane.sealed.size() != previous) lane.sealed.pop_back();
        }
      }
      // An observation error leaves the recorded fence and its owners in
      // place for a later poll or drain. Publish pending_ only on success.
      while (!lane.sealed.empty()) {
        auto event = lane.sealed.front().event;
        if (wait) {
          ops_.wait(event);
        } else if (!ops_.ready(event)) {
          break;
        }
        reusable_.push_back(event);
        lane.sealed.pop_front();
      }
      if (!lane.sealed.empty()) pending = true;
    }
    pending_ = pending;
    if (wait && !failure_) lanes_.clear();
  }

  // Do not close a spare event while a later logical owner might still
  // have to signal a stream. The SDK can serialize even an idle event's
  // destruction with a synchronous free in another queue.
  void close_events() {
    // Every fence has been observed. A destroy error can follow a successful
    // native free, so never retry that handle or poison future submissions.
    std::exception_ptr cleanup;
    auto destroy = [&](Event event) {
      try {
        ops_.destroy(event);
      } catch (...) {
        if (!cleanup) cleanup = std::current_exception();
      }
    };
    if (unrecorded_) {
      auto event = *unrecorded_;
      unrecorded_.reset();
      destroy(event);
    }
    while (!reusable_.empty()) {
      auto event = reusable_.back();
      reusable_.pop_back();
      destroy(event);
    }
    if (cleanup) std::rethrow_exception(cleanup);
  }

 private:
  struct Batch {
    Event event{};
    std::vector<Resource> resources;
  };

  struct Lane {
    std::vector<Resource> open;
    std::deque<Batch> sealed;
  };

  std::map<Stream, Lane> lanes_;

  std::vector<Event> reusable_;
  std::optional<Event> unrecorded_;

  unsigned ticks_ = 0;
  bool pending_ = false;

  Ops ops_;

  std::exception_ptr failure_;
};

}  // namespace infini::rt::detail

#endif  // INFINI_RT_COMPLETION_QUEUE_H_
