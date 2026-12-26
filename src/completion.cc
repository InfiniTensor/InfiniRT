#include <algorithm>
#include <cstdio>
#include <thread>
#include <utility>

#include "capture_scope.h"
#include "completion_state.h"
#include "device_scope.h"
#include "event_ops.h"

namespace infini::rt {
namespace r = runtime;

Completion::Completion(const ExecutionContext& c)
    : state_(std::make_shared<State>(c)) {}

Completion Completion::State::replay(const ExecutionContext& c) {
  Completion result;
  result.state_.reset(new State(c), dispose_replay);
  return result;
}

void Completion::State::dispose_replay(State* state) noexcept {
  if (!state->event || !state->reclaimer) {
    delete state;
    return;
  }
  // A tracked replay always has a queue reference until publication. Only
  // an unobserved, unowned marker can reach this path. Reuse the state as
  // its own intrusive node without allocating inside the deleter.
  auto destination = std::move(state->reclaimer);
  state->close = [](detail::HandleNode* node) noexcept {
    std::unique_ptr<State> item(static_cast<State*>(node));
    auto status = r::EventDestroy(std::exchange(item->event, nullptr));
    if (status != r::kSuccess) detail::ReportEventClose(item->ctx, status);
    return status;
  };
  if (destination->retire_unobserved(state) != r::kSuccess)
    std::fputs("InfiniRT replay event destruction failed\n", stderr);
}

void Completion::State::prepare() {
  event = detail::EventOps{}.create();
  // No handle has escaped yet.
  succeeded.store(false, std::memory_order_relaxed);
}

// Record on the original device even when the submission callback changed it.
// Until this succeeds the queue owns the entry and no handle escapes.
void Completion::State::record() {
  detail::EventOps{}.record(event, ctx.stream);
}

Completion::State::~State() noexcept {
  if (!event) return;
  detail::DeviceScope guard(ctx.device.type(), ctx.device.index());
  if (!guard.active()) {
    std::fputs("InfiniRT completion event context unavailable\n", stderr);
    return;
  }
  auto status = r::EventDestroy(event);
  if (status != r::kSuccess) detail::ReportEventClose(ctx, status);
  if (status != r::kSuccess)
    std::fputs("InfiniRT completion event destruction failed\n", stderr);
}

std::optional<r::Error> Completion::State::finish(bool block, bool collecting,
                                                  Evidence evidence) {
  std::unique_lock<std::mutex> lock(observer, std::defer_lock);
  if (block) {
    lock.lock();
  } else if (!lock.try_lock()) {
    return std::nullopt;
  }
  if (!event) {
    if (collecting && !cleanup) {
      if (!block) return std::nullopt;
      if (publishing == std::this_thread::get_id())
        throw std::logic_error("recursive drain during completion publication");
      finalized.wait(lock, [&] { return cleanup.has_value(); });
    }
    return cleanup.value_or(r::kSuccess);
  }
  if (detail::managed_capture_active())
    throw std::logic_error("completion during graph capture");
  // Queue collectors already selected this device. A public handle may
  // instead be observed from an arbitrary thread.
  std::optional<detail::DeviceScope> guard;
  if (!collecting) guard.emplace(ctx.device.type(), ctx.device.index(), true);
  if (evidence == Evidence::Event) {
    detail::EventOps ops;
    if (block) {
      ops.wait(event);
    } else if (!ops.ready(event)) {
      return std::nullopt;
    }
  }
  // Commit once. Release both locks before entering any SDK destructor.
  std::unique_lock<std::mutex> transfer(ownership);
  consumed = std::exchange(event, nullptr);
  cleanup.reset();
  publishing = std::this_thread::get_id();
  auto destination = std::move(reclaimer);
  auto retired = std::move(owner);
  transfer.unlock();
  lock.unlock();

  // Ownership is independent of both native cleanup phases. A user
  // deleter can signal another stream while a peer queue is freeing memory.
  detail::Reclaimer::Scope retire(destination.get());
  if (retired) {
    detail::DeviceScope restore(ctx.device.type(), ctx.device.index());
    retired.reset();
  }
  close = destroy;
  auto status = detail::Reclaimer::Scope::retire(
      this, [](detail::HandleNode* node) noexcept {
        auto& state = *static_cast<State*>(node);
        state.keeper = state.shared_from_this();
      });
  lock.lock();
  // Deferred cleanup can have completed on another thread by now.
  if (!cleanup) cleanup = status;
  status = *cleanup;
  lock.unlock();
  finalized.notify_all();
  return status;
}

r::Error Completion::State::destroy(detail::HandleNode* node) noexcept {
  auto& state = *static_cast<State*>(node);
  auto owner = std::move(state.keeper);
  auto status = r::EventDestroy(std::exchange(state.consumed, nullptr));
  if (status == r::kSuccess) {
    state.succeeded.store(true, std::memory_order_release);
  } else {
    detail::ReportEventClose(state.ctx, status);
    std::lock_guard<std::mutex> lock(state.observer);
    state.cleanup = status;
  }
  return status;
}

bool Completion::finish(bool block) const {
  if (!state_) throw std::logic_error("empty completion");
  if (state_->succeeded.load(std::memory_order_acquire)) return true;
  // A user deleter can release this handle during observation.
  auto state = state_;
  auto result = state->finish(block);
  if (!result) return false;
  detail::Check(*result, "destroy completion event");
  return true;
}
bool Completion::query() const { return finish(false); }
void Completion::wait() const { finish(true); }

bool Completion::wait_for(std::chrono::nanoseconds timeout) const {
  using namespace std::chrono;
  const auto start = steady_clock::now();
  auto delay = nanoseconds(microseconds(1));
  while (!query()) {
    const auto elapsed =
        duration_cast<nanoseconds>(steady_clock::now() - start);
    if (elapsed >= timeout) return false;
    std::this_thread::sleep_for(std::min(delay, timeout - elapsed));
    delay = std::min(delay * 2, nanoseconds(milliseconds(1)));
  }
  return true;
}
}  // namespace infini::rt
