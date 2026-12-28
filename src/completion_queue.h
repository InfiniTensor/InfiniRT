#pragma once

#include <deque>
#include <exception>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace infini::rt::detail {

// The outer queue owns one immutable stream and serializes operations.
// A checkpoint covers all retirements preceding its record on that stream.
template <class Stream, class Event, class Resource, class Ops, class Marker>
class CompletionQueue {
 public:
  explicit CompletionQueue(Stream stream, Ops ops = Ops{})
      : stream_(stream), ops_(std::move(ops)) {}

  template <class... Args>
  void retire(Args&&... args) {
    if (!batches_) batches_ = std::make_unique<Batches>();
    batches_->open.emplace_back(std::forward<Args>(args)...);
  }

  bool empty() const {
    return !batches_ || (batches_->open.empty() && batches_->sealed.empty());
  }
  bool only_open() const {
    return batches_ && !batches_->open.empty() && batches_->sealed.empty();
  }
  bool deferred() const noexcept { return deferred_; }
  bool drained() const noexcept { return !batches_ && reusable_.empty(); }

  // A confirmed stream boundary also covers an unrecorded prefix.
  void confirm_open() {
    if (batches_->marker) reusable_.push_back(*batches_->marker);
    batches_->marker.reset();
    batches_->open.clear();
    deferred_ = false;
  }

  void collect(bool wait, bool force = false) {
    if (!wait && !force && !deferred_ && ++ticks_ % kPollInterval != 0) return;
    if (!batches_) return;
    auto& b = *batches_;
    std::exception_ptr failure;
    if (!b.open.empty()) {
      deferred_ = true;
      Marker permit;
      if (permit.active) {
        try {
          seal(b);
        } catch (...) {
          // Still poll older batches before reporting the failed seal.
          failure = std::current_exception();
        }
      }
    }
    while (!b.sealed.empty()) {
      auto event = b.sealed.front().event;
      if (wait && !failure) {
        ops_.wait(event);
      } else if (!ops_.ready(event)) {
        break;
      }
      reusable_.push_back(event);
      // Reuse the largest completed buffer without disturbing a failed seal.
      auto& resources = b.sealed.front().resources;
      if (b.open.empty() && b.open.capacity() < resources.capacity()) {
        resources.clear();
        b.open.swap(resources);
      }
      b.sealed.pop_front();
    }
    deferred_ = !b.open.empty();
    if (failure) std::rethrow_exception(failure);
    if (only_open() && Marker::completed(stream_, wait)) confirm_open();
    if (wait && empty()) batches_.reset();
  }

  // Capacity waits recycle events. Only a final drain may close them.
  void close_events() {
    std::exception_ptr cleanup;
    while (!reusable_.empty()) {
      auto event = reusable_.back();
      reusable_.pop_back();
      try {
        ops_.destroy(event);
      } catch (...) {
        // Native destruction may have succeeded. Never retry this handle.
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
  struct Batches {
    std::optional<Event> marker;
    std::vector<Resource> open;
    std::deque<Batch> sealed;
  };

  void seal(Batches& b) {
    // A failed record retains one candidate, never observed before success.
    auto& batch = b.sealed.emplace_back();
    try {
      if (!b.marker) {
        if (reusable_.empty()) {
          b.marker = ops_.create();
        } else {
          b.marker = reusable_.back();
          reusable_.pop_back();
        }
      }
      ops_.record(*b.marker, stream_);
    } catch (...) {
      b.sealed.pop_back();
      throw;
    }
    batch.event = *b.marker;
    b.marker.reset();
    batch.resources.swap(b.open);
  }

  const Stream stream_;
  Ops ops_;
  // Leave the deque unallocated for tracked-only and short-lived queues.
  std::unique_ptr<Batches> batches_;
  std::vector<Event> reusable_;
  static constexpr unsigned kPollInterval = 16;
  unsigned ticks_ = 0;
  bool deferred_ = false;
};

}  // namespace infini::rt::detail
