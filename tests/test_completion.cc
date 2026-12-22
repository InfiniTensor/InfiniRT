#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

namespace {
using namespace infini::rt;
using namespace std::chrono_literals;
namespace r = infini::rt::runtime;
static_assert(!std::is_copy_constructible_v<CompletionQueue>);
static_assert(!std::is_copy_assignable_v<CompletionQueue>);

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class F>
void rejected(F operation) {
  try {
    operation();
  } catch (const std::logic_error&) {
    return;
  }
  throw std::runtime_error("expected logic_error");
}

Resources tracked(std::weak_ptr<int>& token) {
  Resources batch;
  auto owner = std::make_shared<int>(1);
  token = owner;
  batch.hold(owner);
  return batch;
}

void empty_handle() {
  Completion empty;
  check(!empty.valid(), "default handle");
  rejected([&] { empty.query(); });
  rejected([&] { empty.wait(); });
  rejected([&] { empty.wait_for(0ns); });
}

void destroy_in_callback() {
  for (bool cancel : {false, true}) {
    auto queue = std::make_unique<CompletionQueue>(
        ExecutionContext{Device{}, nullptr, 1});
    std::weak_ptr<int> token;
    struct Cancel {};
    bool cancelled = false;
    try {
      auto done = queue->submit_async(tracked(token), [&] {
        queue.reset();
        check(!token.expired(), "destroying queue dropped active owner");
        if (cancel) throw Cancel{};
      });
      check(done.query(), "CPU callback did not complete");
    } catch (const Cancel&) {
      cancelled = true;
    }
    check(cancelled == cancel && token.expired(), "CPU queue destruction");
  }
}

void destructor_reentry(ExecutionContext ctx) {
  bool blocked = false;
  {
    CompletionQueue queue(ctx);
    Resources batch;
    batch.hold(std::shared_ptr<void>(nullptr, [&](void*) {
      try {
        queue.poll();
      } catch (const std::logic_error&) {
        blocked = true;
      }
    }));
    queue.submit_async(std::move(batch), [] {}).release();
  }
  check(blocked, "queue destructor allowed recursive polling");
}

void submissions(ExecutionContext ctx, int devices) {
  const bool cpu = ctx.device.type() == Device::Type::kCpu;
  Completion survivor;
  std::weak_ptr<int> token;
  {
    CompletionQueue queue(ctx);
    bool ran = false;
    auto done = queue.submit_async(tracked(token), [&] {
      check(!token.expired(), "owner missing during callback");
      rejected([&] { (void)queue.submit_async({}, [] {}); });
      ran = true;
    });
    check(ran && done.valid(), "inline submission");
    if (cpu) check(token.expired() && done.query(), "CPU completion");
    auto copy = done;
    done.release();
    check(!done.valid() && copy.valid(), "release affected another handle");
    rejected([&] { done.wait(); });
    std::thread consumer([&] {
      const int prior = devices > 1 ? 1 : 0;
      DeviceGuard guard(ctx.device.type(), prior, true);
      copy.wait();
      int current = -1;
      check(r::GetDevice(&current) == r::kSuccess && current == prior &&
                runtime_device_type() == ctx.device.type(),
            "completion changed the waiting thread's device");
    });
    consumer.join();
    check(token.expired() && copy.query() && copy.wait_for(0ns),
          "wait must retire the submitted owner");
    copy.wait();

    auto polled = queue.submit_async(tracked(token), [] {});
    if (!cpu)
      check(r::StreamSynchronize(ctx.stream) == r::kSuccess, "sync for query");
    check(polled.query() && token.expired(), "query did not retire owner");

    struct Cancel {};
    bool cancelled = false;
    auto storage = ctx.workspace(256);
    auto batch = tracked(token);
    batch.hold(storage);
    try {
      (void)queue.submit_async(std::move(batch), [&] {
        if (!cpu)
          check(r::MemsetAsync(const_cast<void*>(storage.data()), 3, 256,
                               ctx.stream) == r::kSuccess,
                "partial submission");
        throw Cancel{};
      });
    } catch (const Cancel&) {
      cancelled = true;
    }
    check(cancelled && token.expired() == cpu, "partial submission ownership");
    queue.drain();
    check(token.expired(), "failed callback was not drained");

    queue.submit_async(tracked(token), [] {}).release();
    queue.drain();
    check(token.expired(), "discarded completion was not drained");
    survivor = queue.submit_async(tracked(token), [] {});
  }
  check(survivor.query() && token.expired(), "completion outlives queue");
}

#ifdef WITH_NVIDIA
// Keep the callback independent of the test stack and bound the wait even
// when a broken submission path synchronizes before returning its handle.
std::atomic<bool> open{false};
void CUDART_CB gate(void*) {
  const auto limit = std::chrono::steady_clock::now() + 5s;
  while (!open.load() && std::chrono::steady_clock::now() < limit)
    std::this_thread::sleep_for(1ms);
}

void timeout(ExecutionContext ctx) {
  CompletionQueue queue(ctx);
  auto first = queue.submit_async({}, [] {});
  std::weak_ptr<int> token;
  auto blocked = queue.submit_async(tracked(token), [&] {
    check(cudaLaunchHostFunc(ctx.stream, gate, nullptr) == cudaSuccess,
          "enqueue gate");
  });
  check(first.wait_for(2s), "first completion waited on subsequent work");
  check(!blocked.query() && !blocked.wait_for(0ns) && !blocked.wait_for(2ms),
        "timeout reported completion");
  blocked.release();
  queue.poll();
  check(!token.expired(), "released pending owner");
  open.store(true);
  queue.drain();
  check(token.expired(), "pending owner leaked");
}
#endif

#ifdef INFINI_RT_HAS_GRAPH_API
void graphs(ExecutionContext ctx) {
  CompletionQueue queue(ctx);
  auto stale = ctx;
  ++stale.generation;
  CompletionQueue wrong(stale);
  auto scratch = ctx.workspace(256);
  auto* ptr = const_cast<void*>(scratch.data());
  for (bool discard : {false, true}) {
    std::weak_ptr<int> token;
    auto batch = tracked(token);
    batch.hold(scratch);
    auto graph = CapturedGraph::capture(ctx, std::move(batch), [&] {
      rejected([&] { (void)queue.submit_async({}, [] {}); });
      check(r::MemsetAsync(ptr, 7, 256, ctx.stream) == r::kSuccess,
            "capture memset");
    });
    check(!graph.last_completion().valid(), "unlaunched graph");
    rejected([&] { (void)graph.launch_async(stale); });
    graph.launch(ctx);
    auto first = graph.last_completion();
    check(first.valid(), "missing ordinary launch completion");
    first.wait();
    check(!token.expired(), "graph lost fixed resources after launch");
    rejected([&] { graph.release_async(wrong); });
#ifdef WITH_NVIDIA
    open.store(false);
    check(cudaLaunchHostFunc(ctx.stream, gate, nullptr) == cudaSuccess,
          "enqueue graph gate");
#endif
    auto second = graph.launch_async(ctx);
    auto latest = graph.last_completion();
#ifdef WITH_NVIDIA
    CompletionQueue full(ctx, 1);
    auto held = full.submit_async({}, [] {});
    rejected([&] { graph.release_async(full); });
    check(graph.last_completion().valid(), "failed release consumed graph");
    std::atomic<bool> started{false};
    std::thread waiter([&, copy = second] {
      DeviceGuard guard(ctx.device.type(), ctx.device.index(), true);
      started = true;
      copy.wait();
    });
    while (!started.load()) std::this_thread::yield();
    std::this_thread::sleep_for(20ms);
    auto retired = graph.release_async(queue);
    const bool pending = first.query() && !second.query() && !latest.query() &&
                         !token.expired() && !retired.wait_for(2ms);
    open.store(true);
    waiter.join();
    held.wait();
    check(pending, "release blocked on the other waiter");
#else
    auto retired = graph.release_async(queue);
#endif
    check(retired.valid(), "missing graph release completion");
    rejected([&] { graph.launch(ctx); });
    rejected([&] { (void)graph.launch_async(ctx); });
    rejected([&] { graph.release_async(queue); });
    if (discard) {
      retired.release();
      queue.drain();
    } else {
      std::thread consumer([&] { retired.wait(); });
      consumer.join();
    }
    check(token.expired(), "released graph kept its fixed resources");
    check(first.query() && second.query() && latest.query(),
          "launch handle lost after release");
    unsigned char value = 0;
    check(r::Memcpy(&value, ptr, 1, r::kMemcpyDeviceToHost) == r::kSuccess &&
              value == 7,
          "incorrect graph result");
  }
}
#endif
}  // namespace

int main() {
  empty_handle();
  if (DeviceEnabled<Device::Type::kCpu>::value) {
    destroy_in_callback();
    submissions({Device{}, nullptr, 1}, 1);
  }
  const auto type = r::generated_detail::kDefaultDeviceType;
  if (type == Device::Type::kCpu) return 0;
  int devices = 0;
  if (r::GetDeviceCount(type, &devices) != r::kSuccess || devices < 1) {
    std::puts("completion accelerator tests skipped: no device");
    return 0;
  }
  DeviceGuard guard(type, 0, true);
  ExecutionContext ctx{Device(type), nullptr, 1};
  check(r::StreamCreate(&ctx.stream) == r::kSuccess, "create stream");
  submissions(ctx, devices);
  destructor_reentry(ctx);
#ifdef WITH_NVIDIA
  timeout(ctx);
#endif
#ifdef INFINI_RT_HAS_GRAPH_API
  if (capabilities(ctx.device).graph) graphs(ctx);
#endif
  check(r::StreamDestroy(ctx.stream) == r::kSuccess, "destroy stream");
}
