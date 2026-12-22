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
  }

  void check() const {
    if (failure_) std::rethrow_exception(failure_);
  }

  void collect(bool wait = false, bool force = false) {
    check();
    if (!wait && !force && ++ticks_ % 16 != 0) return;
    try {
      for (auto& [stream, lane] : lanes_) {
        if (!lane.open.empty()) {
          auto& batch = lane.sealed.emplace_back();
          if (reusable_.empty()) {
            batch.event = ops_.create();
          } else {
            batch.event = reusable_.back();
            reusable_.pop_back();
          }
          ops_.record(batch.event, stream);
          batch.resources.swap(lane.open);
        }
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
      }
      if (wait) {
        while (!reusable_.empty()) {
          ops_.destroy(reusable_.back());
          reusable_.pop_back();
        }
        lanes_.clear();
      }
    } catch (...) {
      // Completion is uncertain. Keep the checkpoint and remaining owners.
      failure_ = std::current_exception();
      throw;
    }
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

  Ops ops_;

  std::exception_ptr failure_;
};

}  // namespace infini::rt::detail

#endif  // INFINI_RT_COMPLETION_QUEUE_H_
