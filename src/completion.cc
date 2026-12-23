#include <algorithm>
#include <cstdio>
#include <thread>

#include "capture_scope.h"
#include "completion_state.h"
#include "device_scope.h"
#include "event_ops.h"

namespace infini::rt {
namespace r = runtime;

Completion::Completion(const ExecutionContext& c)
    : state_(std::make_shared<State>(c)) {}

void Completion::State::prepare() { event = detail::EventOps{}.create(); }

// Record on the original device even when the submission callback changed it.
// Until this succeeds the queue owns the entry and no handle escapes.
void Completion::State::record() {
  detail::EventOps{}.record(event, ctx.stream);
}

Completion::State::~State() noexcept {
  if (!event) return;
  detail::DeviceScope guard(ctx.device.type(), ctx.device.index());
  if (!guard.active() || r::EventDestroy(event) != r::kSuccess)
    std::fputs("InfiniRT completion event destruction failed\n", stderr);
}

std::optional<r::Error> Completion::State::finish(bool block) {
  std::unique_lock<std::mutex> lock(observer, std::defer_lock);
  if (block) {
    lock.lock();
  } else if (!lock.try_lock()) {
    return std::nullopt;
  }
  if (!event) return cleanup;
  if (detail::managed_capture_active())
    throw std::logic_error("completion during graph capture");
  detail::DeviceScope guard(ctx.device.type(), ctx.device.index(), true);
  detail::EventOps ops;
  if (block) {
    ops.wait(event);
  } else if (!ops.ready(event)) {
    return std::nullopt;
  }
  cleanup = r::EventDestroy(event);
  std::unique_lock<std::mutex> transfer(ownership);
  event = nullptr;
  // External deleters can re-enter the API. Publish the completed state first.
  auto destination = std::move(reclaimer);
  auto retired = std::move(owner);
  transfer.unlock();
  lock.unlock();
  // Publish readiness before retiring arbitrary owners. Only built-in
  // finalizers that can wait on later device work are handed off.
  detail::Reclaimer::Scope retire(destination.get());
  retired.reset();
  return cleanup;
}

bool Completion::finish(bool block) const {
  auto state = state_;
  if (!state) throw std::logic_error("empty completion");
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
