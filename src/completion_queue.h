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
struct UnrestrictedMarker {
  bool active = true;
  template <class Stream>
  static bool completed(Stream, bool) {
    return false;
  }
};
template <class Stream, class Event, class Resource, class Ops,
          class Marker = UnrestrictedMarker>
class CompletionQueue {
 public:
  explicit CompletionQueue(Ops ops = Ops{}) : ops_(std::move(ops)) {}

  template <class... Args>
  void retire(Stream stream, Args&&... args) {
    lanes_[stream].open.emplace_back(std::forward<Args>(args)...);
    pending_ = true;
  }

  bool empty() const { return !pending_; }
  // The outer queue has one stream. An open prefix and an exceptional
  // submission can share a single blocking proof of completion.
  bool only_open(Stream stream) const {
    return lanes_.size() == 1 && lanes_.begin()->first == stream &&
           lanes_.begin()->second.sealed.empty() &&
           !lanes_.begin()->second.open.empty();
  }
  void confirm_open() {
    auto& lane = lanes_.begin()->second;
    if (lane.marker) reusable_.push_back(*lane.marker);
    lane.marker.reset();
    lane.open.clear();
    pending_ = deferred_ = false;
  }
  bool deferred() const noexcept { return deferred_; }
  bool drained() const noexcept { return lanes_.empty() && reusable_.empty(); }

  void collect(bool wait = false, bool force = false) {
    collect(wait, force, [](Stream) {});
  }

  template <class Validate>
  void collect(bool wait, bool force, Validate validate) {
    collect_known(wait, force, validate);
    if (wait) close_events();
  }

  void collect_known(bool wait, bool force = false) {
    collect_known(wait, force, [](Stream) {});
  }

  // Let the outer queue progress independent completions before reporting
  // a marker failure. Observation errors still interrupt a wait.
  template <class Validate>
  void collect_known(bool wait, bool force, Validate validate) {
    if (!wait && !force && !deferred_ && ++ticks_ % kPollInterval != 0) return;
    if (!wait && !pending_) return;
    std::exception_ptr failure;
    // Preflight every affected lane before recording or querying any event.
    // A temporarily captured stream can be retried after capture ends.
    for (const auto& [stream, lane] : lanes_)
      if (!lane.open.empty() || !lane.sealed.empty()) validate(stream);
    bool pending = false;
    bool deferred = false;
    for (auto& [stream, lane] : lanes_) {
      if (!lane.open.empty()) {
        // Do not accept another callback until this prefix has a boundary.
        // A failed create has no event. A failed record retains exactly one
        // candidate, never queried or waited on until a record succeeds.
        deferred_ = true;
        Marker permit;
        if (permit.active) {
          const auto previous = lane.sealed.size();
          try {
            auto& batch = lane.sealed.emplace_back();
            if (!lane.marker) {
              if (reusable_.empty()) {
                lane.marker = ops_.create();
              } else {
                lane.marker = reusable_.back();
                reusable_.pop_back();
              }
            }
            ops_.record(*lane.marker, stream);
            batch.event = *lane.marker;
            lane.marker.reset();
            batch.resources.swap(lane.open);
          } catch (...) {
            if (lane.sealed.size() != previous) lane.sealed.pop_back();
            if (!failure) failure = std::current_exception();
          }
        }
      }
      // An observation error leaves the recorded fence and its owners in
      // place for a later poll or drain. Publish pending_ only on success.
      while (!lane.sealed.empty()) {
        auto event = lane.sealed.front().event;
        if (wait && !failure) {
          ops_.wait(event);
        } else if (!ops_.ready(event)) {
          break;
        }
        reusable_.push_back(event);
        // Recycle one buffer per lane without displacing a failed seal.
        auto& resources = lane.sealed.front().resources;
        if (lane.open.empty() && lane.open.capacity() < resources.capacity()) {
          resources.clear();
          lane.open.swap(resources);
        }
        lane.sealed.pop_front();
      }
      // If a physical release prevented recording, first retire all prior
      // owners. Only a confirmed stream boundary can replace the marker.
      if (!lane.open.empty()) {
        if (!failure && lane.sealed.empty() &&
            Marker::completed(stream, wait)) {
          if (lane.marker) {
            reusable_.push_back(*lane.marker);
            lane.marker.reset();
          }
          lane.open.clear();
        } else {
          deferred = true;
        }
      }
      if (!lane.sealed.empty() || deferred) pending = true;
    }
    deferred_ = deferred;
    pending_ = pending;
    if (failure) std::rethrow_exception(failure);
    if (wait && !pending) lanes_.clear();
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
    std::optional<Event> marker;
    std::vector<Resource> open;
    std::deque<Batch> sealed;
  };

  std::map<Stream, Lane> lanes_;

  std::vector<Event> reusable_;
  // Amortize opportunistic checks. Poll, pressure and retries bypass this.
  static constexpr unsigned kPollInterval = 16;

  unsigned ticks_ = 0;
  bool pending_ = false;
  bool deferred_ = false;

  Ops ops_;
};

}  // namespace infini::rt::detail

#endif  // INFINI_RT_COMPLETION_QUEUE_H_
