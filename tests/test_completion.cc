#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

#include "device_probe.h"

#if defined(__linux__) && defined(WITH_NVIDIA)
#include <dlfcn.h>
#endif

#include "../src/reclamation.h"
#include "completion_faults.h"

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

template <class F>
void failed(F operation) {
  try {
    operation();
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("expected backend error");
}

// Independent queues may close concurrently. Announcing a physical free
// must stop new closes and wait for the last existing close on every thread.
void concurrent_reclamation() {
  std::promise<void> entered, release;
  auto resume = release.get_future();
  auto peer = std::async(std::launch::async, [&] {
    detail::SdkPhase close;
    check(close.active, "peer close not admitted");
    entered.set_value();
    check(resume.wait_for(15s) == std::future_status::ready, "close stalled");
  });
  check(entered.get_future().wait_for(5s) == std::future_status::ready,
        "peer close did not start");

  std::atomic<int> freeing{0};
  std::promise<void> finish;
  auto gate = finish.get_future().share();
  auto reclaim = [&] {
    detail::PhysicalPhase phase;
    detail::PhysicalPhase nested;
    ++freeing;
    check(gate.wait_for(15s) == std::future_status::ready, "free stalled");
  };
  std::future<void> first, second;
  {
    detail::SdkPhase last;
    check(last.active, "independent close not admitted");
    first = std::async(std::launch::async, reclaim);
    second = std::async(std::launch::async, reclaim);
    const auto limit = std::chrono::steady_clock::now() + 5s;
    while (detail::SdkPhase{}.active) {
      check(std::chrono::steady_clock::now() < limit, "free not announced");
      std::this_thread::yield();
    }
    release.set_value();
    peer.get();
    check(!freeing.load(), "free overlapped an outstanding close");
  }
  const auto limit = std::chrono::steady_clock::now() + 5s;
  while (freeing.load() != 2) {
    check(std::chrono::steady_clock::now() < limit, "lost free wakeup");
    std::this_thread::yield();
  }
  check(!detail::SdkPhase{}.active, "close admitted during free");
  finish.set_value();
  first.get();
  second.get();
  check(detail::SdkPhase{}.active, "close admission did not reopen");
}

// Observers may publish to the same reclaimer while a physical free on
// another thread excludes SDK closes. Report the failed close just once.
void concurrent_deferred_cleanup() {
  struct Node : detail::HandleNode {
    int pins = 0, closes = 0;
    r::Error status = r::kSuccess;
  };
  Node nodes[4];
  const auto failure = static_cast<r::Error>(1);
  nodes[1].status = failure;
  detail::Reclaimer reclaimer(Device{});
  {
    detail::PhysicalPhase freeing;
    std::future<void> observers[4];
    for (int i = 0; i < 4; ++i) {
      observers[i] = std::async(std::launch::async, [&, i] {
        auto& node = nodes[i];
        node.close = [](detail::HandleNode* p) noexcept {
          auto& item = *static_cast<Node*>(p);
          ++item.closes;
          return item.status;
        };
        detail::Reclaimer::Scope scope(&reclaimer);
        auto pin = [](detail::HandleNode* p) noexcept {
          ++static_cast<Node*>(p)->pins;
        };
        check(detail::Reclaimer::Scope::retire(&node, pin) == r::kSuccess,
              "deferred close reported before collection");
      });
    }
    for (auto& observer : observers) observer.get();
    check(reclaimer.collect_handles(false) == r::kSuccess &&
              reclaimer.has_handles(),
          "poll lost deferred handles");
    for (const auto& node : nodes)
      check(node.pins == 1 && !node.closes, "premature close");
  }
  check(reclaimer.collect_handles(false) == failure,
        "lost deferred close error");
  check(!reclaimer.has_handles() &&
            reclaimer.collect_handles(true) == r::kSuccess,
        "retried a consumed handle");
  for (const auto& node : nodes)
    check(node.closes == 1, "deferred close count");
}

void deferred_handle_pin() {
  struct Node : detail::HandleNode {
    int pins = 0;
    int closes = 0;
  };
  auto pin = [](detail::HandleNode* handle) noexcept {
    ++static_cast<Node*>(handle)->pins;
  };
  for (bool defer : {false, true}) {
    Node node;
    node.close = [](detail::HandleNode* handle) noexcept {
      ++static_cast<Node*>(handle)->closes;
      return r::kSuccess;
    };
    detail::Reclaimer reclaimer(Device{});
    {
      detail::Reclaimer::Scope scope(&reclaimer);
      auto retire = [&] {
        check(detail::Reclaimer::Scope::retire(&node, pin) == r::kSuccess,
              "retire SDK handle");
      };
      if (defer) {
        detail::PhysicalPhase phase;
        retire();
      } else {
        retire();
      }
    }
    check(reclaimer.has_handles() == defer && node.pins == int(defer) &&
              node.closes == int(!defer),
          "pin only queued handles before collection");
    check(reclaimer.collect_handles(false) == r::kSuccess &&
              !reclaimer.has_handles() && node.closes == 1,
          "close SDK handle exactly once");
  }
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
    rejected([&] { ctx.wait(done); });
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
    ctx.wait(copy);
    auto invalid = ctx;
    invalid.generation = 0;
    rejected([&] { invalid.wait(copy); });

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
#ifdef WITH_NVIDIA
void reverse_retirement(ExecutionContext ctx) {
  auto scratch = ctx.workspace(256);
  enum class Mode { Poll, Batch, Tracked };
  for (auto mode : {Mode::Poll, Mode::Batch, Mode::Tracked}) {
    const bool drain = mode != Mode::Poll;
    static std::atomic<bool> entered, released, timed_out;
    open = entered = released = timed_out = false;
    CompletionQueue queue(ctx);
    std::weak_ptr<int> earlier, later;
    auto batch = tracked(earlier);
    batch.hold(scratch);
    if (drain)
      batch.hold(
          std::shared_ptr<void>(nullptr, [](void*) { released = true; }));
    auto graph = CapturedGraph::capture(ctx, std::move(batch), [&] {
      check(cudaMemsetAsync(const_cast<void*>(scratch.data()), 7, 256,
                            ctx.stream) == cudaSuccess,
            "reverse retirement capture");
    });
    check(cudaLaunchHostFunc(ctx.stream, gate, nullptr) == cudaSuccess,
          "first retirement gate");
    graph.launch_async(ctx).release();
    cudaEvent_t marker{};
    check(cudaEventCreate(&marker) == cudaSuccess &&
              cudaEventRecord(marker, ctx.stream) == cudaSuccess,
          "mark graph completion");
    auto block = [&] {
      check(cudaLaunchHostFunc(
                ctx.stream,
                [](void*) {
                  entered = true;
                  const auto limit = std::chrono::steady_clock::now() + 5s;
                  while (!released && std::chrono::steady_clock::now() < limit)
                    std::this_thread::sleep_for(1ms);
                  timed_out = !released;
                },
                nullptr) == cudaSuccess,
            "second retirement gate");
    };
    if (mode == Mode::Batch)
      queue.submit(tracked(later), block);
    else
      queue.submit_async(tracked(later), block).release();
    graph.release_async(queue).release();
    check(!earlier.expired(), "graph retired before replay");
    if (drain) {
      // Neither event is ready when drain enters. Only retiring the
      // earlier graph can unblock the later task.
      auto opener = std::async(std::launch::async, [] {
        std::this_thread::sleep_for(50ms);
        open = true;
      });
      queue.drain();
      opener.get();
    } else {
      open = true;
      const auto limit = std::chrono::steady_clock::now() + 2s;
      while (!entered && std::chrono::steady_clock::now() < limit)
        std::this_thread::sleep_for(1ms);
      check(entered && cudaEventQuery(marker) == cudaSuccess,
            "graph was not ready at second gate");
      queue.poll();
      check(earlier.expired() && !later.expired(), "reverse queue poll");
      released = true;
      queue.drain();
    }
    check(!timed_out && earlier.expired() && later.expired(),
          "reverse queue drain");
    check(cudaEventDestroy(marker) == cudaSuccess, "destroy graph marker");
  }
}

#ifdef __linux__
void user_context(ExecutionContext ctx, int devices) {
  // The test executable, like the library, must load without libcuda.
  auto driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  check(driver != nullptr, "load CUDA driver");
  using Create = CUresult (*)(CUcontext*, unsigned, CUdevice);
  auto create = reinterpret_cast<Create>(dlsym(driver, "cuCtxCreate_v2"));
  auto destroy = reinterpret_cast<decltype(&cuCtxDestroy)>(
      dlsym(driver, "cuCtxDestroy_v2"));
  auto select = reinterpret_cast<decltype(&cuCtxSetCurrent)>(
      dlsym(driver, "cuCtxSetCurrent"));
  auto current = reinterpret_cast<decltype(&cuCtxGetCurrent)>(
      dlsym(driver, "cuCtxGetCurrent"));
  check(create && destroy && select && current, "CUDA context entry points");
  CUcontext primary{}, owner{};
  check(current(&primary) == CUDA_SUCCESS && primary &&
            create(&owner, 0, 0) == CUDA_SUCCESS && owner != primary,
        "create user context");
  check(!r::CurrentGraphContext(ctx.stream).valid(), "accepted foreign stream");
  rejected([&] { CompletionQueue foreign(ctx); });
  check(r::StreamCreate(&ctx.stream) == r::kSuccess, "user context stream");
  auto verify = [&] {
    CUcontext active{};
    check(current(&active) == CUDA_SUCCESS && active == owner &&
              r::CurrentGraphContext(ctx.stream).valid(),
          "lost user context");
  };
  check(capabilities(ctx.device).graph, "user context capabilities");
  verify();
  for (bool bind_primary : {false, true}) {
    std::shared_ptr<std::byte> data;
    {
      MultiStreamMemoryPool pool(ctx.device,
                                 {infini::rt::MemoryPoolPolicy::OnDemand});
      data = pool.allocate_shared(256, ctx.stream);
      check(r::MemsetAsync(data.get(), 7, 256, ctx.stream) == r::kSuccess &&
                r::StreamSynchronize(ctx.stream) == r::kSuccess,
            "user context pool write");
    }
    std::async(std::launch::async, [&] {
      if (bind_primary)
        check(select(primary) == CUDA_SUCCESS, "select primary context");
      CUcontext before{}, after{};
      check(current(&before) == CUDA_SUCCESS &&
                before == (bind_primary ? primary : nullptr),
            "unexpected initial thread context");
      const int frees = r::frees, streams = r::streams_destroyed;
      data.reset();
      check(current(&after) == CUDA_SUCCESS && after == before,
            "pool cleanup changed the worker context");
      check(r::frees == frees + 1 && r::streams_destroyed == streams + 1,
            "last owner failed to release the user context pool");
    }).get();
    verify();
  }
  if (devices > 1) {
    check(capabilities(Device(ctx.device.type(), 1)).device_available,
          "other device capabilities");
    verify();
  }
  {
    CompletionQueue queue(ctx);
    bool invoked = false;
    std::async(std::launch::async, [&] {
      check(select(primary) == CUDA_SUCCESS, "select foreign context");
      rejected([&] { queue.submit({}, [&] { invoked = true; }); });
      check(select(owner) == CUDA_SUCCESS, "select queue context");
      queue.poll();
    }).get();
    check(!invoked, "foreign queue callback ran");
    verify();
    auto scratch = ctx.workspace(256);
    verify();
    auto graph = CapturedGraph::capture(ctx, {}, [&] {
      check(cudaMemsetAsync(const_cast<void*>(scratch.data()), 5, 256,
                            ctx.stream) == cudaSuccess,
            "user context capture");
    });
    graph.launch_async(ctx).wait();
    verify();
    queue
        .submit_async({},
                      [&] {
                        check(select(primary) == CUDA_SUCCESS,
                              "change context in callback");
                      })
        .wait();
    verify();
    bool changed = false;
    failed([&] {
      queue
          .submit_async({},
                        [&] {
                          changed = cudaSetDevice(devices - 1) == cudaSuccess;
                          throw std::runtime_error("partial submission");
                        })
          .release();
    });
    check(changed, "change device");
    verify();
    queue.drain();
  }
  verify();
  check(r::ReleaseMemoryPool() == r::kSuccess, "retire user context arena");
  check(r::StreamDestroy(ctx.stream) == r::kSuccess &&
            destroy(owner) == CUDA_SUCCESS && select(primary) == CUDA_SUCCESS,
        "destroy user context");
  dlclose(driver);
}
#endif
#endif

#ifdef __linux__
void publication(ExecutionContext ctx) {
  CompletionQueue queue(ctx);
  std::weak_ptr<int> token;
  auto done = queue.submit_async(tracked(token), [] {});
  auto copy = done;
  r::collecting = &queue;
  r::observing = &copy;
  r::published = false;
  const auto prior = execution_diagnostics().native_close_failures;
  r::fail_destroy = true;
  int before = r::events_destroyed;
  failed([&] { done.wait(); });
  r::collecting = nullptr;
  auto info = execution_diagnostics();
  check(info.native_close_failures == prior + 1 &&
            info.last_status == r::injected_error &&
            info.last_generation == ctx.generation &&
            info.last_device == ctx.device,
        "completion cleanup diagnostics missing");
  check(r::published && !r::observing && token.expired(),
        "readiness unavailable inside SDK cleanup");
  failed([&] { copy.query(); });
  failed([&] { copy.wait(); });
  failed([&] { ctx.wait(copy); });
  failed([&] { queue.poll(); });
  queue.drain();
  check(r::events_destroyed == before + 1, "retried SDK destruction");
}

void delayed_marker(ExecutionContext ctx) {
  for (bool callback_error : {false, true}) {
    for (bool batched : {false, true}) {
      CompletionQueue queue(ctx);
      std::weak_ptr<int> first, partial, last;
      r::pending = true;
      queue.submit_async(tracked(first), [] {}).release();
      int runs = 0;
      r::fail_record = !callback_error;
      failed([&] {
        queue
            .submit_async(tracked(partial),
                          [&] {
                            ++runs;
                            if (callback_error)
                              throw std::runtime_error("partial work");
                          })
            .release();
      });
      check(!r::fail_record && runs == 1, "initial submission failure");

      // The pending head used to hide the missing marker. A failed
      // retry must reject the next callback, including ordinary submit.
      int marker = r::record_attempts;
      auto submit = [&] {
        auto work = [&] {
          ++runs;
          check(r::record_attempts == marker + 1, "late marker");
        };
        if (batched)
          queue.submit(tracked(last), work);
        else
          queue.submit_async(tracked(last), work).release();
      };
      r::fail_record = true;
      failed(submit);
      check(
          !r::fail_record && runs == 1 && !partial.expired() && last.expired(),
          "failed marker retry admitted work or lost ownership");
      marker = r::record_attempts;
      submit();
      check(runs == 2 && !first.expired() && !partial.expired() &&
                !last.expired(),
            "pending work replayed or released");
      r::pending = false;
      queue.drain();
      check(first.expired() && partial.expired() && last.expired(),
            "missing marker recovery");
    }
  }
}

void drain_query_failure(ExecutionContext ctx) {
  CompletionQueue queue(ctx);
  std::weak_ptr<int> batch, single;
  r::pending = true;
  queue.submit(tracked(batch), [] {});
  queue.poll();  // Seal the ordinary batch before synchronizing.
  queue.submit_async(tracked(single), [] {}).release();
  check(r::StreamSynchronize(ctx.stream) == r::kSuccess, "sync drain test");
  r::pending = false;
  r::fail_query = r::fail_wait = true;
  failed([&] { queue.drain(); });
  check(!r::fail_query && r::fail_wait && batch.expired() && !single.expired(),
        "drain failed to isolate a query error");
  r::fail_wait = false;
  queue.drain();
  check(single.expired(), "drain query retry");
}

void drain_wait_failure(ExecutionContext ctx) {
  CompletionQueue queue(ctx);
  std::weak_ptr<int> first, second;
  int runs = 0;
  r::pending = true;
  queue.submit_async(tracked(first), [&] { ++runs; }).release();
  queue.submit_async(tracked(second), [&] { ++runs; }).release();
  r::wait_attempts = r::query_attempts = 0;
  r::fail_wait = true;
  failed([&] { queue.drain(); });
  r::pending = false;
  // Both were polled before the wait. Only the second may be polled again.
  check(r::wait_attempts == 1 && r::query_attempts == 3 && !first.expired() &&
            !second.expired(),
        "drain blocked or lost pending work after a wait error");
  queue.drain();
  check(first.expired() && second.expired() && runs == 2,
        "drain wait retry leaked or repeated work");
}

// A physical free is waiting for a logical owner on this queue. An open
// batch and a throwing submission have no recorded event to poll.
void mixed_prefix(ExecutionContext ctx) {
  auto scratch = ctx.workspace(256);
  auto graph = CapturedGraph::capture(ctx, {}, [&] {
    check(r::MemsetAsync(const_cast<void*>(scratch.data()), 77, 256,
                         ctx.stream) == r::kSuccess,
          "capture mixed batch");
  });
  std::promise<void> started, retired;
  CompletionQueue queue(ctx);
  Resources tail;
  tail.hold(std::shared_ptr<int>(new int, [&](int* p) {
    delete p;
    retired.set_value();
  }));
  queue.submit({}, [] {});
  int calls = 0;
  try {
    (void)queue.submit_async(std::move(tail), [&] {
      ++calls;
      graph.launch(ctx);
      throw 42;
    });
  } catch (int) {
  }
  auto peer = std::async(std::launch::async, [&] {
    detail::PhysicalPhase release;
    started.set_value();
    return retired.get_future().wait_for(2s);
  });
  started.get_future().wait();
  queue.drain();
  check(peer.get() == std::future_status::ready && calls == 1,
        "mixed batch waited for physical reclamation");
  unsigned char value = 0;
  check(r::Memcpy(&value, scratch.data(), 1, r::kMemcpyDeviceToHost) ==
                r::kSuccess &&
            value == 77,
        "mixed batch lost graph work");
}

void pool_cleanup(ExecutionContext ctx) {
  for (auto* fault : {&r::fail_create, &r::fail_record, &r::fail_wait}) {
    MultiStreamMemoryPool pool(ctx.device,
                               {infini::rt::MemoryPoolPolicy::OnDemand});
    auto* ptr = pool.allocate(256, ctx.stream);
    pool.release(ptr);
    *fault = true;
    r::frees = 0;
    failed([&] { pool.trim(); });
    check(!*fault && !r::frees, "premature pool free");
    // The failed checkpoint cannot cover a later retirement.
    auto* next = pool.allocate(256, ctx.stream);
    check(next == ptr, "lost block after trim failure");
    check(r::MemsetAsync(next, 9, 256, ctx.stream) == r::kSuccess,
          "write after trim failure");
    pool.release(next);
    r::events_destroyed = 0;
    pool.trim();
    check(r::frees == 1 && r::events_destroyed == 2, "pool trim retry");
  }
  enum class Fault { None, Destroy, TrimDestroy, TrimWait };
  for (auto fault :
       {Fault::None, Fault::Destroy, Fault::TrimDestroy, Fault::TrimWait}) {
    {
      MultiStreamMemoryPool pool(ctx.device,
                                 {infini::rt::MemoryPoolPolicy::OnDemand});
      auto* data = pool.allocate(256, ctx.stream);
      check(r::MemsetAsync(data, 3, 256, ctx.stream) == r::kSuccess,
            "pool work");
      pool.release(data);
      r::frees = r::streams_destroyed = r::events_destroyed = 0;
      r::fail_destroy = fault == Fault::Destroy || fault == Fault::TrimDestroy;
      r::fail_wait = fault == Fault::TrimWait;
      if (fault == Fault::TrimDestroy || fault == Fault::TrimWait) {
        failed([&] { pool.trim(); });
        check(!r::fail_wait && !r::fail_destroy && !r::frees &&
                  !r::streams_destroyed &&
                  r::events_destroyed == (fault == Fault::TrimDestroy),
              "pool trim released an unconfirmed block or event");
      }
    }
    check(!r::fail_destroy && r::frees == 1 && r::streams_destroyed == 1 &&
              r::events_destroyed == 1,
          "pool cleanup lost or retried a native resource");
  }
}

void graph_cleanup(ExecutionContext ctx) {
  auto scratch = ctx.workspace(256);
  {
    CompletionQueue queue(ctx);
    std::weak_ptr<int> token;
    auto graph = CapturedGraph::capture(ctx, tracked(token), [&] {
      check(r::MemsetAsync(const_cast<void*>(scratch.data()), 1, 256,
                           ctx.stream) == r::kSuccess,
            "capture immediate retirement test");
    });
    auto replay = graph.launch_async(ctx);
    check(r::StreamSynchronize(ctx.stream) == r::kSuccess, "sync replay");
    r::fail_destroy = true;
    auto retired = graph.release_async(queue);
    check(token.expired() && !r::fail_destroy, "completed graph retained");
    rejected([&] { graph.launch(ctx); });
    failed([&] { retired.query(); });
    failed([&] { replay.wait(); });
    queue.drain();
  }
  enum class Fault { Destroy, BatchDestroy, Query, BatchQuery, BatchWait };
  for (auto fault : {Fault::Destroy, Fault::BatchDestroy, Fault::Query,
                     Fault::BatchQuery, Fault::BatchWait}) {
    CompletionQueue queue(ctx);
    std::weak_ptr<int> token, earlier;
    auto batch = tracked(token);
    batch.hold(scratch);
    auto graph = CapturedGraph::capture(ctx, std::move(batch), [&] {
      check(r::MemsetAsync(const_cast<void*>(scratch.data()), 1, 256,
                           ctx.stream) == r::kSuccess,
            "capture cleanup test");
    });
    Completion first;
    if (fault == Fault::Destroy || fault == Fault::Query)
      first = queue.submit_async(tracked(earlier), [] {});
    else
      queue.submit(tracked(earlier), [] {});
    graph.launch_async(ctx).release();
    r::pending = true;
    graph.release_async(queue).release();
    queue.poll();  // Seal any ordinary batch while all events are pending.
    r::pending = false;
    check(!token.expired() && !earlier.expired(), "owners lost before poll");
    check(r::StreamSynchronize(ctx.stream) == r::kSuccess, "cleanup sync");
    if (fault == Fault::Destroy) {
      r::fail_destroy = true;
      failed([&] { first.wait(); });
      failed([&] { queue.poll(); });
      failed([&] { first.query(); });
    } else if (fault == Fault::BatchDestroy) {
      r::fail_destroy = true;
      failed([&] { queue.drain(); });
    } else {
      if (fault == Fault::BatchWait) {
        r::fail_wait = true;
        failed([&] { queue.drain(); });
      } else {
        r::fail_query = true;
        failed([&] { queue.poll(); });
      }
      check(!r::fail_wait && !r::fail_query && !earlier.expired(),
            "unconfirmed checkpoint released");
    }
    check(!r::fail_destroy && token.expired(), "completed graph retained");
    queue.drain();
    check(earlier.expired(), "checkpoint retry failed");
    auto next = queue.submit_async(tracked(token), [] {});
    r::fail_query = true;
    failed([&] { queue.poll(); });
    check(!token.expired(), "unconfirmed work released");
    queue.drain();
    check(next.query() && token.expired(), "queue recovery");
  }
}
#endif

void graphs(ExecutionContext ctx) {
  CompletionQueue queue(ctx);
  std::unique_ptr<CompletionQueue> cpu;
  if (DeviceEnabled<Device::Type::kCpu>::value)
    cpu = std::make_unique<CompletionQueue>(
        ExecutionContext{Device{}, nullptr, 1});
  int callbacks = 0;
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
      if (cpu) {
        auto work = [&] { ++callbacks; };
        rejected([&] { cpu->submit({}, work); });
        rejected([&] { (void)cpu->submit_async({}, work); });
        rejected([&] { cpu->poll(); });
        rejected([&] { cpu->drain(); });
      }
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
#if defined(__linux__) || defined(WITH_NVIDIA)
    CompletionQueue full(ctx, 1);
    auto held = full.submit_async({}, [] {});
#ifdef __linux__
    r::pending = true;
#endif
    rejected([&] { graph.release_async(full); });
    check(graph.last_completion().valid(), "failed release consumed graph");
#ifdef __linux__
    r::pending = false;
    r::entered_wait = false;
    r::hold_wait = true;
#endif
    std::atomic<bool> started{false};
    std::thread waiter([&, copy = second] {
      DeviceGuard guard(ctx.device.type(), ctx.device.index(), true);
      started = true;
      copy.wait();
    });
    const auto limit = std::chrono::steady_clock::now() + 5s;
#ifdef __linux__
    while (!r::entered_wait.load() && std::chrono::steady_clock::now() < limit)
      std::this_thread::yield();
#else
    while (!started.load() && std::chrono::steady_clock::now() < limit)
      std::this_thread::yield();
    std::this_thread::sleep_for(20ms);
#endif
    auto retired = graph.release_async(queue);
    const bool pending = first.query() && !second.query() && !latest.query() &&
                         !token.expired() && !retired.wait_for(2ms);
#ifdef __linux__
    r::hold_wait = false;
#endif
#ifdef WITH_NVIDIA
    open.store(true);
#endif
    waiter.join();
#ifdef __linux__
    check(r::entered_wait.load(), "did not observe event wait");
#endif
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
    check(callbacks == 0, "CPU callback ran during capture or replay");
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

int main(int argc, char** argv) {
  const auto type = r::generated_detail::kDefaultDeviceType;
  if (type == Device::Type::kCpu ||
      (argc == 2 && std::strcmp(argv[1], "--host") == 0)) {
    empty_handle();
    deferred_handle_pin();
    concurrent_reclamation();
    concurrent_deferred_cleanup();
    destroy_in_callback();
    submissions({Device{}, nullptr, 1}, 1);
    return 0;
  }
  int devices;
  if (int status = test::ProbeDevices(type, devices)) return status;
  DeviceGuard guard(type, 0, true);
  ExecutionContext ctx{Device(type), nullptr, 1};
  check(r::StreamCreate(&ctx.stream) == r::kSuccess, "create stream");
  if (devices > 1 && r::GetExtensionCapabilities().stream_context) {
    auto foreign = ctx;
    foreign.device = Device(type, 1);
    rejected([&] { CompletionQueue wrong(foreign); });
  }
  submissions(ctx, devices);
  destructor_reentry(ctx);
#ifdef WITH_NVIDIA
  timeout(ctx);
#endif
#ifdef INFINI_RT_HAS_GRAPH_API
#ifdef __linux__
  publication(ctx);
  delayed_marker(ctx);
  drain_query_failure(ctx);
  drain_wait_failure(ctx);
  pool_cleanup(ctx);
#endif
  if (capabilities(ctx.device).graph) {
    graphs(ctx);
#ifdef WITH_NVIDIA
    reverse_retirement(ctx);
#ifdef __linux__
    check(r::ReleaseMemoryPool() == r::kSuccess, "retire primary arena");
    user_context(ctx, devices);
#endif
#endif
#ifdef __linux__
    mixed_prefix(ctx);
    graph_cleanup(ctx);
#endif
  }
#endif
  check(r::StreamDestroy(ctx.stream) == r::kSuccess, "destroy stream");
}
