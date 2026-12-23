#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

#include "../src/completion_queue.h"

#if defined(__linux__) && defined(WITH_NVIDIA)
#include <dlfcn.h>
#endif

#if defined(__linux__) && defined(INFINI_RT_HAS_GRAPH_API)
// Interpose only the generic entry points in this test executable. Force a
// pending handoff independently of replay speed or SDK host callback support.
namespace infini::rt::runtime {
namespace {
using Backend = generated_detail::DefaultErrorRuntime;
// CNRT uses 1 for not-ready. A query failure must be distinguishable from
// a successful poll of unfinished work on every backend.
constexpr Error injected_error = static_cast<Error>(
    Backend::kEventNotReady == static_cast<Error>(1) ? 2 : 1);
thread_local Completion* observing = nullptr;
thread_local CompletionQueue* collecting = nullptr;
thread_local bool published = false;
thread_local bool pending = false, fail_destroy = false, fail_query = false;
thread_local bool fail_wait = false, fail_create = false, fail_record = false;
thread_local int frees = 0, streams_destroyed = 0, events_destroyed = 0;
thread_local int record_attempts = 0, wait_attempts = 0, query_attempts = 0;
std::atomic<bool> hold_wait{false}, entered_wait{false};
}  // namespace

Error EventCreate(Event* event) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::EventCreate(
        reinterpret_cast<Runtime<Device::Type::kCpu>::Event*>(event)));
#endif
  if (std::exchange(fail_create, false)) return injected_error;
  return Backend::EventCreate(reinterpret_cast<Backend::Event*>(event));
}

Error EventRecord(Event event, Stream stream) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu) {
    using Host = Runtime<Device::Type::kCpu>;
    return static_cast<Error>(
        Host::EventRecord(reinterpret_cast<Host::Event>(event),
                          reinterpret_cast<Host::Stream>(stream)));
  }
#endif
  ++record_attempts;
  if (std::exchange(fail_record, false)) return injected_error;
  return Backend::EventRecord(reinterpret_cast<Backend::Event>(event), stream);
}

// Stop a real waiter while it owns the observation lock, including on
// devices without a stream host callback. Never replace the SDK wait.
Error EventSynchronize(Event event) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(
        Runtime<Device::Type::kCpu>::EventSynchronize(event));
#endif
  ++wait_attempts;
  if (std::exchange(fail_wait, false)) return injected_error;
  if (hold_wait.load()) {
    entered_wait.store(true);
    const auto limit =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (hold_wait.load() && std::chrono::steady_clock::now() < limit)
      std::this_thread::yield();
  }
  return Backend::EventSynchronize(reinterpret_cast<Backend::Event>(event));
}

Error EventQuery(Event event) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::EventQuery(event));
#endif
  ++query_attempts;
  if (pending) return Backend::kEventNotReady;
  if (std::exchange(fail_query, false)) return injected_error;
  return Backend::EventQuery(reinterpret_cast<Backend::Event>(event));
}

Error EventDestroy(Event event) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::EventDestroy(event));
#endif
  if (auto* copy = std::exchange(observing, nullptr)) {
    // Neither completion lock may span a native handle destructor.
    published = copy->query();
    collecting->poll();
  }
  auto status = Backend::EventDestroy(reinterpret_cast<Backend::Event>(event));
  if (status == kSuccess) ++events_destroyed;
  if (status == kSuccess && std::exchange(fail_destroy, false))
    return injected_error;
  return status;
}

Error Free(void* ptr) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::Free(ptr));
#endif
  auto status = Backend::Free(ptr);
  if (status == kSuccess && ptr) ++frees;
  return status;
}

Error FreeAsync(void* ptr, Stream stream) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::FreeAsync(
        ptr, reinterpret_cast<Runtime<Device::Type::kCpu>::Stream>(stream)));
#endif
  auto status =
      Backend::FreeAsync(ptr, reinterpret_cast<Backend::Stream>(stream));
  if (status == kSuccess && ptr) ++frees;
  return status;
}

Error StreamDestroy(Stream stream) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::StreamDestroy(
        reinterpret_cast<Runtime<Device::Type::kCpu>::Stream>(stream)));
#endif
  auto status =
      Backend::StreamDestroy(reinterpret_cast<Backend::Stream>(stream));
  if (status == kSuccess) ++streams_destroyed;
  return status;
}
}  // namespace infini::rt::runtime
#endif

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

void batched_cleanup() {
  struct Ops {
    int* destroyed;
    int next = 0;
    int create() { return ++next; }
    void record(int, int) {}
    bool ready(int) { return false; }
    void wait(int) {}
    void destroy(int) {
      if (++*destroyed == 1) throw std::runtime_error("destroy");
    }
  };
  int destroyed = 0;
  detail::CompletionQueue<int, int, std::shared_ptr<int>, Ops> queue(
      Ops{&destroyed});
  auto owner = std::make_shared<int>(0);
  queue.retire(1, owner);
  queue.retire(2, owner);
  // Seal both lanes before waiting so the second cannot reuse the first
  // event. This exercises destruction of two independent native handles.
  queue.collect(false, true);
  failed([&] { queue.collect(true); });
  check(queue.drained() && destroyed == 2 && owner.use_count() == 1,
        "cleanup failure blocked another event");
  queue.retire(1, owner);
  queue.collect(true);
  check(destroyed == 3, "destroyed event retried");
}

void deferred_checkpoint() {
  struct Permit {
    bool active = false;
    static bool completed(int stream, bool wait) {
      if (stream == 1 && !wait) throw std::runtime_error("query failed");
      return wait || stream == 2;
    }
  };
  struct Ops {
    int create() { throw std::logic_error("created during release"); }
    void record(int, int) { throw std::logic_error("recorded during release"); }
    bool ready(int) { return false; }
    void wait(int) {}
    void destroy(int) {}
  };
  detail::CompletionQueue<int, int, std::shared_ptr<int>, Ops, Permit> queue;
  auto owner = std::make_shared<int>(0);
  queue.retire(2, owner);
  queue.collect(false, true);
  check(!queue.deferred() && owner.use_count() == 1, "idle batch retained");
  queue.retire(3, owner);
  queue.collect(false, true);
  check(queue.deferred() && owner.use_count() == 2, "busy batch retired");
  queue.retire(1, owner);
  failed([&] { queue.collect(false, true); });
  check(queue.deferred() && owner.use_count() == 3, "query lost ownership");
  queue.collect(true);
  check(queue.drained() && !queue.deferred() && owner.use_count() == 1,
        "stream wait did not retire deferred batches");
}

void sealed_before_marker_failure() {
  struct Marker {};
  struct Counts {
    int created = 0, records = 0, polls = 0, waits = 0, destroyed = 0;
    bool complete = false;
  };
  struct Ops {
    Counts& c;
    bool fail_create;
    int create() {
      if (++c.created == 2 && fail_create) throw Marker{};
      return c.created;
    }
    void record(int event, int) {
      ++c.records;
      if (event == 2) throw Marker{};
    }
    bool ready(int event) {
      check(event == 1, "queried unrecorded event");
      ++c.polls;
      return c.complete;
    }
    void wait(int event) {
      check(event == 1, "waited on unrecorded event");
      ++c.waits;
    }
    void destroy(int event) {
      check(event == 1 || (event == 2 && !fail_create), "invalid destroy");
      check(!(c.destroyed & event), "repeated destroy");
      c.destroyed |= event;
    }
  };
  auto expect_marker = [](auto operation) {
    try {
      operation();
    } catch (const Marker&) {
      return;
    }
    throw std::runtime_error("lost marker failure");
  };
  for (bool create : {false, true}) {
    for (int ready_at : {0, 1, 2}) {
      Counts c;
      detail::CompletionQueue<int, int, std::shared_ptr<int>, Ops> queue(
          Ops{c, create});
      auto earlier = std::make_shared<int>(0);
      auto later = std::make_shared<int>(1);
      queue.retire(1, earlier);
      queue.collect(false, true);
      queue.retire(1, later);
      for (int i = 0; i < 3; ++i) {
        c.complete = i == ready_at;
        expect_marker([&] { queue.collect(i == 2, true); });
        check(earlier.use_count() == (i < ready_at ? 2 : 1) &&
                  queue.empty() == (i >= ready_at),
              "sealed batch did not progress");
      }
      expect_marker([&] { queue.retire(1, earlier); });
      expect_marker([&] { queue.collect(true); });
      check(!queue.drained() && later.use_count() == 2 && c.created == 2 &&
                c.records == (create ? 1 : 2) && c.waits == (ready_at == 2) &&
                c.polls == (ready_at == 0 ? 2 : 3) &&
                c.destroyed == (create ? 1 : 3),
            "failed batch retried or released");
    }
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
      MultiStreamMemoryPool pool(ctx.device);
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
  r::fail_destroy = true;
  int before = r::events_destroyed;
  failed([&] { done.wait(); });
  r::collecting = nullptr;
  check(r::published && !r::observing && token.expired(),
        "readiness unavailable inside SDK cleanup");
  failed([&] { copy.query(); });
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

void pool_cleanup(ExecutionContext ctx) {
  for (auto* fault : {&r::fail_create, &r::fail_record, &r::fail_wait}) {
    MultiStreamMemoryPool pool(ctx.device);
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
      MultiStreamMemoryPool pool(ctx.device);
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

int main() {
  batched_cleanup();
  deferred_checkpoint();
  sealed_before_marker_failure();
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
    user_context(ctx, devices);
#endif
#endif
#ifdef __linux__
    graph_cleanup(ctx);
#endif
  }
#endif
  check(r::StreamDestroy(ctx.stream) == r::kSuccess, "destroy stream");
}
