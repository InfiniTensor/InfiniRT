#ifndef INFINI_RT_COMPLETION_QUEUE_H_
#define INFINI_RT_COMPLETION_QUEUE_H_

#include <deque>
#include <exception>
#include <map>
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

  bool empty() const { return !pending_; }
  bool drained() const noexcept {
    return lanes_.empty() && reusable_.empty() && !failure_;
  }

  void collect(bool wait = false, bool force = false) {
    collect(wait, force, [](Stream) {});
  }

  template <class Validate>
  void collect(bool wait, bool force, Validate validate) {
    check();
    if (!wait && !force && ++ticks_ % 16 != 0) return;
    // Preflight every affected lane before recording or querying any event.
    // A temporarily captured stream can be retried after capture ends.
    for (const auto& [stream, lane] : lanes_)
      if (!lane.open.empty() || !lane.sealed.empty()) validate(stream);
    bool pending = false;
    for (auto& [stream, lane] : lanes_) {
      if (!lane.open.empty()) {
        try {
          auto& batch = lane.sealed.emplace_back();
          if (reusable_.empty()) {
            batch.event = ops_.create();
          } else {
            batch.event = reusable_.back();
            reusable_.pop_back();
          }
          ops_.record(batch.event, stream);
          batch.resources.swap(lane.open);
        } catch (...) {
          // Never query a partially created or unrecorded checkpoint.
          failure_ = std::current_exception();
          throw;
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
    if (!wait) return;
    // Every fence has been observed. A destroy error can follow a successful
    // native free, so never retry that handle or poison future submissions.
    lanes_.clear();
    std::exception_ptr cleanup;
    while (!reusable_.empty()) {
      auto event = reusable_.back();
      reusable_.pop_back();
      try {
        ops_.destroy(event);
      } catch (...) {
        if (!cleanup) cleanup = std::current_exception();
      }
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

  unsigned ticks_ = 0;
  bool pending_ = false;

  Ops ops_;

  std::exception_ptr failure_;
};

}  // namespace infini::rt::detail

#endif  // INFINI_RT_COMPLETION_QUEUE_H_
