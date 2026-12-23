#include <cuda.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <thread>
#include <utility>

namespace {
using namespace std::chrono_literals;
using namespace infini::rt;

void check(bool ok, int line) {
  if (!ok) {
    std::fprintf(stderr, "NVIDIA reclaim check failed at line %d\n", line);
    std::abort();
  }
}
#define CHECK(expr) check((expr), __LINE__)

std::atomic<int> frees{0};
std::atomic<bool> fail_destroy{false};
std::atomic<void*> allocation{nullptr};
std::atomic<bool> fail_record{false};
std::atomic<int> records{0};
std::atomic<bool> fail_create{false}, freeing{false};
std::atomic<bool> hold_free{false};
std::atomic<bool> hold_wait{false}, waiting{false};
std::atomic<int> created{0}, events{0}, execs{0}, graphs{0}, allocations{0};
constexpr std::size_t block_size = 4u << 20;
// Check the observer's path even on drivers that do not serialize SDK
// destruction behind a synchronous free on another thread.
thread_local bool observing = false;
}  // namespace

namespace infini::rt::runtime {
Error Malloc(void** ptr, std::size_t bytes) {
  if (bytes == block_size) ++allocations;
  return cudaMalloc(ptr, bytes);
}

Error EventCreate(Event* event) {
  CHECK(!observing);
  if (fail_create.exchange(false)) return cudaErrorMemoryAllocation;
  ++created;
  return cudaEventCreate(reinterpret_cast<cudaEvent_t*>(event));
}

Error EventDestroy(Event event) {
  CHECK(!observing);
  ++events;
  auto result = cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event));
  if (result == cudaSuccess && fail_destroy.exchange(false))
    return cudaErrorInvalidValue;
  return result;
}

Error EventSynchronize(Event event) {
  if (hold_wait) {
    waiting = true;
    auto deadline = std::chrono::steady_clock::now() + 2s;
    while (hold_wait) {
      CHECK(std::chrono::steady_clock::now() < deadline);
      std::this_thread::yield();
    }
  }
  return cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event));
}

Error GraphExecDestroy(GraphExec exec) {
  CHECK(!observing);
  ++execs;
  return cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec));
}

Error GraphDestroy(Graph graph) {
  CHECK(!observing);
  ++graphs;
  return cudaGraphDestroy(reinterpret_cast<cudaGraph_t>(graph));
}

Error EventRecord(Event event, Stream stream) {
  CHECK(!observing);
  ++records;
  if (fail_record.exchange(false)) return cudaErrorInvalidValue;
  return cudaEventRecord(reinterpret_cast<cudaEvent_t>(event), stream);
}

// An expired weak_ptr alone cannot detect a leaked backing allocation.
Error Free(void* ptr) {
  bool tracked = ptr == allocation.load();
  if (tracked) freeing = true;
  auto result = cudaFree(ptr);
  // Keep reclamation active until the observer returns, even when this
  // driver releases the allocation without waiting for the tail.
  if (tracked && hold_free) {
    auto deadline = std::chrono::steady_clock::now() + 3s;
    while (hold_free) {
      CHECK(std::chrono::steady_clock::now() < deadline);
      std::this_thread::sleep_for(1ms);
    }
  }
  if (tracked && result == cudaSuccess) ++frees;
  return result;
}

Error FreeAsync(void* ptr, Stream stream) {
  bool tracked = ptr == allocation.load();
  auto result = cudaFreeAsync(ptr, stream);
  if (tracked && result == cudaSuccess) ++frees;
  return result;
}
}  // namespace infini::rt::runtime

namespace {
struct Gate {
  unsigned* flag;
  CUdeviceptr address;

  void close_on(cudaStream_t stream) const {
    __atomic_store_n(flag, 0, __ATOMIC_SEQ_CST);
    CHECK(cuStreamWaitValue32(stream, address, 1, CU_STREAM_WAIT_VALUE_EQ) ==
          CUDA_SUCCESS);
    CHECK(cudaStreamQuery(stream) == cudaErrorNotReady);
  }
  void open() const { __atomic_store_n(flag, 1, __ATOMIC_SEQ_CST); }
};

// The watchdog is only a deadlock escape. Winning the race to open the
// gate always fails the test, regardless of what the observer returned.
template <class F>
void with_watchdog(Gate gate, F observe) {
  std::thread watchdog([=] {
    auto deadline = std::chrono::steady_clock::now() + 3s;
    while (!__atomic_load_n(gate.flag, __ATOMIC_SEQ_CST)) {
      if (std::chrono::steady_clock::now() >= deadline) {
        CHECK(__atomic_exchange_n(gate.flag, 1, __ATOMIC_SEQ_CST) == 1);
        return;
      }
      std::this_thread::sleep_for(1ms);
    }
  });
  observe();
  watchdog.join();
}

enum class Mode { Query, Timed, Wait, GraphEarly, GraphLate, Drain };

void run(ExecutionContext ctx, bool pooled, Mode mode, Gate start, Gate tail) {
  std::fprintf(stderr, "pooled=%d mode=%d\n", pooled, int(mode));
  CompletionQueue queue(ctx);
  Resources resources;
  void* data;
  if (pooled) {
    MultiStreamMemoryPool pool(ctx.device);
    auto block = pool.allocate_shared(4096, ctx.stream);
    data = block.get();
    resources.hold(std::move(block));
  } else {
    auto storage = Storage::allocate(ctx.device, 4096);
    data = const_cast<void*>(storage.data());
    resources.hold(storage);
  }
  allocation = data;
  frees = 0;
  auto work = [&] {
    CHECK(cudaMemsetAsync(data, 1, 4096, ctx.stream) == cudaSuccess);
  };
  auto observe = [&](auto action) {
    // A is definitely complete before B starts waiting for the host.
    CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
    tail.close_on(ctx.stream);
    with_watchdog(tail, [&] {
      action();
      tail.open();
    });
  };
  if (mode == Mode::Drain) {
    // Keep all three checkpoints pending through submission. Only retiring
    // the middle owner can unblock the last checkpoint during drain.
    start.close_on(ctx.stream);
    queue.submit_async(std::move(resources), work).release();
    Resources middle;
    middle.hold(std::shared_ptr<void>(nullptr, [tail](void*) { tail.open(); }));
    queue.submit_async(std::move(middle), [] {}).release();
    queue.submit_async({}, [&] { tail.close_on(ctx.stream); }).release();
    CHECK(frees == 0);
    with_watchdog(tail, [&] {
      start.open();
      queue.drain();
    });
  } else if (mode == Mode::GraphEarly || mode == Mode::GraphLate) {
    auto graph = CapturedGraph::capture(ctx, std::move(resources), work);
    auto done = graph.launch_async(ctx);
    if (mode == Mode::GraphEarly) done = graph.release_async(queue);
    observe([&] {
      if (mode == Mode::GraphLate) done = graph.release_async(queue);
      CHECK(done.query());
    });
  } else {
    auto done = queue.submit_async(std::move(resources), work);
    observe([&] {
      if (mode == Mode::Query)
        CHECK(done.query());
      else if (mode == Mode::Timed)
        CHECK(done.wait_for(5ms));
      else
        done.wait();
    });
  }
  CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
  queue.drain();
  CHECK(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(frees == 1);
}

void check_data(void* data, unsigned char value) {
  unsigned char bytes[4096];
  CHECK(cudaMemcpy(bytes, data, sizeof(bytes), cudaMemcpyDeviceToHost) ==
        cudaSuccess);
  for (auto b : bytes) CHECK(b == value);
}

enum class Second {
  Query,
  Timed,
  Wait,
  Poll,
  Drain,
  Graph,
  Transfer,
  Retired,
  Concurrent,
  Replay,
  OlderReplay,
  DropReplay,
  DropReplayAtPoll,
  PlainTransfer,
  PendingTransfer,
  Throwing,
  PendingThrow,
  External
};

void consecutive(ExecutionContext ctx, Second mode, Gate start, Gate tail,
                 bool pinned = false) {
  std::fprintf(stderr, "second=%d pinned=%d\n", int(mode), pinned);
  CompletionQueue queue(ctx), other(ctx);
  Resources first;
  std::unique_ptr<ReusableMemoryPool> pool;
  std::byte* data;
  if (pinned) {
    pool = std::make_unique<ReusableMemoryPool>(ctx.device);
    data = pool->allocate(4096);
    pool->begin_pin_mode();
    pool->retain_for_capture(data);
    first.hold(pool->commit_pin_mode());
    CHECK(cudaStreamSynchronize(pool->stream()) == cudaSuccess);
  } else {
    auto storage = Storage::allocate(ctx.device, 4096);
    data = static_cast<std::byte*>(const_cast<void*>(storage.data()));
    first.hold(storage);
  }
  allocation = data;
  frees = 0;
  auto output = Storage::allocate(ctx.device, 4096);
  auto* dst = const_cast<void*>(output.data());
  auto work = [&] {
    CHECK(cudaMemsetAsync(dst, 2, 4096, ctx.stream) == cudaSuccess);
  };
  const bool replay = mode == Second::Graph || mode == Second::Transfer ||
                      mode == Second::Retired;
  auto graph = CapturedGraph::capture(ctx, {}, work);
  start.close_on(ctx.stream);
  auto a = queue.submit_async(std::move(first), [&] {
    CHECK(cudaMemsetAsync(data, 1, 4096, ctx.stream) == cudaSuccess);
  });
  Resources second;
  const bool signal = mode == Second::Poll || mode == Second::Drain;
  if (signal)
    second.hold(std::shared_ptr<void>(nullptr, [tail](void*) { tail.open(); }));
  // Exercise both same-queue and independent-queue observations.
  auto& owner = mode == Second::Drain ? queue : other;
  auto b = replay ? graph.launch_async(ctx)
                  : owner.submit_async(std::move(second), work);
  if (mode == Second::Retired) b = graph.release_async(owner);
  CHECK(frees == 0);
  start.open();
  CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
  check_data(data, 1);
  check_data(dst, 2);
  if (pool) pool->deallocate(data);
  tail.close_on(pool ? pool->stream() : ctx.stream);
  pool.reset();
  with_watchdog(tail, [&] {
    CHECK(a.query());
    // Give a premature synchronous free time to enter the CUDA driver.
    std::this_thread::sleep_for(30ms);
    if (mode == Second::Poll || mode == Second::Retired)
      owner.poll();
    else if (mode == Second::Drain)
      owner.drain();
    else if (mode == Second::Transfer)
      CHECK(graph.release_async(owner).query());
    else if (mode == Second::Timed)
      CHECK(b.wait_for(5ms));
    else if (mode == Second::Wait)
      b.wait();
    else
      CHECK(b.query());
    if (!signal) tail.open();
  });
  CHECK(b.query());
  queue.drain();
  other.drain();
  CHECK(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(frees == 1);
}

void independent(ExecutionContext ctx, Second mode, Gate start, Gate tail) {
  std::fprintf(stderr, "independent=%d\n", int(mode));
  ExecutionContext other = ctx;
  CHECK(runtime::StreamCreate(&other.stream) == runtime::kSuccess);
  {
    auto a = std::make_unique<CompletionQueue>(ctx);
    CompletionQueue b(other);
    std::shared_ptr<void> external;
    Resources first, second;
    {
      auto storage = ctx.workspace(4096);
      allocation = const_cast<void*>(storage.data());
      first.hold(storage);
      if (mode == Second::External) external = storage.retain();
    }
    freeing = false;
    frees = created = events = execs = graphs = 0;
    a->submit_async(std::move(first), [] {}).wait();
    auto output = other.workspace(8192);
    auto* dst = const_cast<void*>(output.data());
    const bool older = mode == Second::OlderReplay ||
                       mode == Second::DropReplay ||
                       mode == Second::DropReplayAtPoll;
    const bool plain =
        mode == Second::PlainTransfer || mode == Second::PendingTransfer;
    const bool throwing =
        mode == Second::Throwing || mode == Second::PendingThrow;
    const bool pending =
        mode == Second::PendingTransfer || mode == Second::PendingThrow;
    int signals = 0;
    second.hold(std::shared_ptr<void>(nullptr, [&](void*) {
      ++signals;
      if (!older && mode != Second::External) tail.open();
    }));
    auto work = [&] {
      CHECK(cudaMemsetAsync(dst, 7, 4096, other.stream) == cudaSuccess);
    };
    auto observe = [&](Completion done, CapturedGraph* graph) {
      if (!pending) CHECK(cudaStreamSynchronize(other.stream) == cudaSuccess);
      CHECK(signals == (older ? 1 : 0));
      // Without an exact marker, completion must be provable independently
      // of the stream awaiting the owner's signal.
      tail.close_on(plain || throwing ? ctx.stream : other.stream);
      with_watchdog(tail, [&] {
        hold_free = mode != Second::Drain;
        std::thread cleanup([&] {
          CHECK(cudaSetDevice(0) == cudaSuccess);
          if (mode == Second::External)
            external.reset();
          else if (mode == Second::Timed || mode == Second::Transfer)
            a.reset();
          else
            a->drain();
        });
        auto deadline = std::chrono::steady_clock::now() + 2s;
        while (!freeing) {
          CHECK(std::chrono::steady_clock::now() < deadline);
          std::this_thread::yield();
        }
        observing = mode != Second::Drain;
        if (mode == Second::DropReplay) {
          done.release();
          CHECK(!done.valid());
          tail.open();
        } else if (mode == Second::DropReplayAtPoll) {
          b.poll();
          CHECK(done.query());
          tail.open();
        } else if (plain || throwing) {
          if (pending) {
            if (plain) {
              try {
                graph->release_async(b);
                CHECK(false);
              } catch (const std::runtime_error& error) {
                CHECK(std::strstr(error.what(), "temporarily unavailable"));
              }
            } else {
              b.poll();
            }
            CHECK(signals == 0);
            start.open();
            CHECK(cudaStreamSynchronize(other.stream) == cudaSuccess);
          }
          if (plain)
            done = graph->release_async(b);
          else
            b.poll();
          CHECK(signals == 1);
        } else if (mode == Second::Replay || mode == Second::OlderReplay ||
                   mode == Second::External) {
          // The tail requires the first observer to return. Releasing
          // logical owners alone cannot wake it.
          CHECK(done.query());
          CHECK(signals == (mode == Second::Replay ? 0 : 1));
          tail.open();
        } else if (mode == Second::Concurrent) {
          waiting = false;
          hold_wait = true;
          std::thread waiter([copy = done] {
            CHECK(cudaSetDevice(0) == cudaSuccess);
            observing = true;
            copy.wait();
          });
          deadline = std::chrono::steady_clock::now() + 2s;
          while (!waiting) {
            CHECK(std::chrono::steady_clock::now() < deadline);
            std::this_thread::yield();
          }
          auto transferred = graph->release_async(b);
          hold_wait = false;
          waiter.join();
          CHECK(transferred.query());
        } else if (mode == Second::Poll)
          b.poll();
        else if (mode == Second::Drain)
          b.drain();
        else if (mode == Second::Timed)
          CHECK(done.wait_for(5ms));
        else if (mode == Second::Wait)
          done.wait();
        else if (graph)
          CHECK(graph->release_async(b).query());
        else
          CHECK(done.query());
        if (mode != Second::DropReplay && !throwing) CHECK(done.query());
        observing = false;
        hold_free = false;
        cleanup.join();
        if (mode == Second::Replay) CHECK(graph->release_async(b).query());
        CHECK(signals == 1);
      });
      if (mode == Second::Timed) {
        fail_destroy = true;
        auto copy = done;
        auto expect_error = [](auto action) {
          try {
            action();
            CHECK(false);
          } catch (const std::runtime_error&) {
          }
        };
        expect_error([&] { b.poll(); });
        expect_error([&] { copy.wait(); });
        expect_error([&] { (void)done.query(); });
        CHECK(!fail_destroy);
      }
      b.drain();
      CHECK(frees == 1 && signals == 1);
      const int expected = plain ? 1 : (older ? 3 : 2);
      CHECK(events == expected + (mode == Second::DropReplayAtPoll));
      CHECK(events == created);
      check_data(dst, 7);
    };
    if (mode == Second::Graph || mode == Second::Transfer ||
        mode == Second::Retired || mode == Second::Concurrent ||
        mode == Second::Replay || older || plain) {
      auto graph = CapturedGraph::capture(other, std::move(second), work);
      start.close_on(other.stream);
      Completion done;
      if (plain)
        graph.launch(other);
      else
        done = graph.launch_async(other);
      if (mode == Second::Retired) done = graph.release_async(b);
      if (!pending) start.open();
      if (mode == Second::Graph) done.wait();
      if (older) {
        // Keep only the first replay's handle after retiring the graph.
        graph.launch_async(other).wait();
        graph.release_async(b).wait();
        if (mode == Second::DropReplayAtPoll) {
          Resources retained;
          retained.hold(std::make_shared<Completion>(std::move(done)));
          done = b.submit_async(std::move(retained), [] {});
        }
      }
      observe(std::move(done), mode == Second::Retired ? nullptr : &graph);
      CHECK(execs == 1 && graphs == 1);
    } else if (throwing) {
      if (pending) start.close_on(other.stream);
      struct CallbackFailure {};
      int calls = 0;
      try {
        b.submit_async(std::move(second), [&] {
           ++calls;
           work();
           throw CallbackFailure{};
         }).release();
        CHECK(false);
      } catch (const CallbackFailure&) {
      }
      observe({}, nullptr);
      CHECK(calls == 1);
    } else {
      observe(b.submit_async(std::move(second), work), nullptr);
    }
  }
  CHECK(runtime::StreamDestroy(other.stream) == runtime::kSuccess);
}

enum class Loop { Poll, Query, Graph };

void bounded(ExecutionContext ctx, Loop mode) {
  CompletionQueue queue(ctx, 1, block_size);
  allocations = 0;
  for (int i = 0; i < 128; ++i) {
    Resources resources;
    std::weak_ptr<void> owner;
    void* ptr;
    {
      auto storage = ctx.workspace(block_size);
      owner = storage.retain();
      ptr = const_cast<void*>(storage.data());
      resources.hold(storage);
    }
    auto work = [&] {
      CHECK(cudaMemsetAsync(ptr, i, block_size, ctx.stream) == cudaSuccess);
    };
    if (mode == Loop::Graph) {
      auto graph = CapturedGraph::capture(ctx, std::move(resources), work);
      graph.launch(ctx);
      graph.release_async(queue).wait();
    } else if (mode == Loop::Query) {
      auto done = queue.submit_async(std::move(resources), work);
      CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
      CHECK(done.query());
    } else {
      queue.submit(std::move(resources), work);
      queue.poll();
    }
    CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
    queue.poll();
    CHECK(owner.expired());
  }
  std::fprintf(stderr, "bounded mode=%d allocations=%d\n", int(mode),
               allocations.load());
  CHECK(allocations > 0 && allocations <= 2);
  queue.drain();
}

enum class Mixed { DrainSpare, Exact, Sealed, Reuse };

// B cannot release its owner until the start gate opens. Closing a spare
// event or creating/recording a marker for the tail before observing B can
// block behind A's free, which is waiting for B's signal.
void mixed(ExecutionContext ctx, Gate start, Gate tail, Mixed mode) {
  std::fprintf(stderr, "mixed=%d\n", int(mode));
  auto other = ctx;
  CHECK(runtime::StreamCreate(&other.stream) == runtime::kSuccess);
  {
    CompletionQueue a(ctx), b(other);
    Resources first, second;
    {
      auto memory = ctx.workspace(4096);
      allocation = const_cast<void*>(memory.data());
      first.hold(memory);
    }
    freeing = false;
    a.submit_async(std::move(first), [] {}).wait();
    if (mode == Mixed::DrainSpare || mode == Mixed::Reuse) {
      b.submit({}, [] {});
      b.poll();
      CHECK(cudaStreamSynchronize(other.stream) == cudaSuccess);
      b.poll();
    }
    int signals = 0;
    second.hold(std::shared_ptr<void>(nullptr, [&](void*) {
      ++signals;
      tail.open();
    }));
    auto first_work = [&] { start.close_on(other.stream); };
    if (mode == Mixed::Sealed) {
      b.submit(std::move(second), first_work);
      b.poll();
    } else {
      b.submit_async(std::move(second), first_work).release();
    }
    if (mode == Mixed::DrainSpare) {
      tail.close_on(other.stream);
    } else {
      cudaEvent_t ready;
      CHECK(cudaEventCreate(&ready) == cudaSuccess);
      CHECK(cudaEventRecord(ready, other.stream) == cudaSuccess);
      b.submit({}, [&] { tail.close_on(other.stream); });
      start.open();
      CHECK(cudaEventSynchronize(ready) == cudaSuccess);
      CHECK(cudaEventDestroy(ready) == cudaSuccess);
      CHECK(signals == 0);
    }
    with_watchdog(tail, [&] {
      hold_free = mode != Mixed::DrainSpare;
      std::thread cleanup([&] {
        CHECK(cudaSetDevice(0) == cudaSuccess);
        a.drain();
      });
      auto deadline = std::chrono::steady_clock::now() + 2s;
      while (!freeing) {
        CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
      }
      if (mode == Mixed::DrainSpare) {
        std::thread release([&] {
          std::this_thread::sleep_for(25ms);
          start.open();
        });
        b.drain();
        release.join();
      } else {
        observing = true;
        b.poll();
        observing = false;
        hold_free = false;
      }
      CHECK(signals == 1);
      cleanup.join();
    });
    b.drain();
    CHECK(cudaStreamSynchronize(other.stream) == cudaSuccess);
  }
  CHECK(runtime::StreamDestroy(other.stream) == runtime::kSuccess);
}

void retention_limit(ExecutionContext ctx) {
  CompletionQueue queue(ctx, 8, block_size);
  std::weak_ptr<void> retired;
  std::uint64_t previous = 0;
  void* previous_address = nullptr;
  auto consume = [&](std::size_t bytes) {
    Resources resources;
    {
      auto storage = ctx.workspace(bytes);
      CHECK(retired.expired() && storage.id() != previous);
      if (previous_address && bytes == block_size)
        CHECK(storage.data() == previous_address);
      previous = storage.id();
      previous_address = const_cast<void*>(storage.data());
      retired = storage.retain();
      resources.hold(storage);
    }
    queue.submit_async(std::move(resources), [] {}).wait();
    CHECK(retired.expired());
  };
  consume(block_size);
  consume(block_size);
  consume(block_size / 2);
  bool rejected = false;
  int runs = 0;
  try {
    queue.submit({}, [&] { ++runs; });
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  CHECK(rejected && !runs);
  queue.drain();
  queue.submit({}, [&] { ++runs; });
  queue.drain();
  CHECK(runs == 1);
}

// Keep another queue inside its physical release phase without blocking
// the replay stream. A graph can outlive thousands of observed replays.
void replay_limit(ExecutionContext ctx) {
  auto other = ctx;
  CHECK(runtime::StreamCreate(&other.stream) == runtime::kSuccess);
  {
    CompletionQueue queue(ctx);
    Resources first;
    {
      auto storage = ctx.workspace(4096);
      allocation = const_cast<void*>(storage.data());
      first.hold(storage);
    }
    queue.submit_async(std::move(first), [] {}).wait();
    auto output = other.workspace(8192);
    Resources inputs;
    inputs.hold(output);
    auto* dst = const_cast<void*>(output.data());
    auto graph = CapturedGraph::capture(other, std::move(inputs), [&] {
      CHECK(cudaMemsetAsync(dst, 9, 8192, other.stream) == cudaSuccess);
    });
    graph.launch_async(other).wait();
    freeing = false;
    hold_free = true;
    created = events = 0;
    std::thread cleanup([&] {
      CHECK(cudaSetDevice(0) == cudaSuccess);
      queue.drain();
    });
    auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!freeing) {
      CHECK(std::chrono::steady_clock::now() < deadline);
      std::this_thread::yield();
    }
    constexpr int limit = 256;
    int runs = 0;
    for (; runs < 2 * limit; ++runs) {
      Completion done;
      try {
        done = graph.launch_async(other);
      } catch (const std::runtime_error&) {
        CHECK(created - events >= limit);
        break;
      }
      done.wait();
      CHECK(created - events <= limit + 1);
    }
    std::fprintf(stderr, "replays=%d pending=%d\n", runs, created - events);
    hold_free = false;
    cleanup.join();
    graph.launch_async(other).wait();
    CHECK(created == events);
    check_data(dst, 9);
  }
  CHECK(runtime::StreamDestroy(other.stream) == runtime::kSuccess);
}

void pool_limit(ExecutionContext ctx, bool pinned) {
  CompletionQueue queue(ctx, 256, 1024);
  Resources resources;
  if (pinned) {
    ReusableMemoryPool pool(ctx.device);
    auto* data = pool.allocate(4096);
    pool.begin_pin_mode();
    pool.retain_for_capture(data);
    resources.hold(pool.commit_pin_mode());
    CHECK(cudaStreamSynchronize(pool.stream()) == cudaSuccess);
    pool.deallocate(data);
  } else {
    MultiStreamMemoryPool pool(ctx.device);
    auto block = pool.allocate_shared(4096, ctx.stream);
    resources.hold(Storage::import(ctx.device, block.get(), 4096, block,
                                   MemoryKind::Device));
  }
  queue.submit_async(std::move(resources), [] {}).wait();
  queue.poll();
  int runs = 0;
  try {
    queue.submit({}, [&] { ++runs; });
    CHECK(false);
  } catch (const std::runtime_error&) {
    CHECK(runs == 0);
  }
  queue.drain();
  queue.submit({}, [&] { ++runs; });
  queue.drain();
  CHECK(runs == 1);
}

void peer(ExecutionContext ctx) {
  int count;
  CHECK(cudaGetDeviceCount(&count) == cudaSuccess);
  if (count < 2) {
    std::fprintf(stderr, "peer reclaim requires two visible devices\n");
    return;
  }
  CompletionQueue queue(ctx);
  auto dst = Storage::allocate(ctx.device, 4096);
  auto* out = const_cast<void*>(dst.data());
  CHECK(cudaSetDevice(1) == cudaSuccess);
  unsigned* host;
  CUdeviceptr addr;
  CHECK(cudaHostAlloc(&host, sizeof(unsigned), cudaHostAllocMapped) ==
        cudaSuccess);
  CHECK(cuMemHostGetDevicePointer(&addr, host, 0) == CUDA_SUCCESS);
  Gate gate{host, addr};
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
        cudaSuccess);
  gate.open();
  auto probe = cuStreamWaitValue32(stream, addr, 1, CU_STREAM_WAIT_VALUE_EQ);
  if (probe == CUDA_ERROR_NOT_SUPPORTED) {
    std::fprintf(stderr, "device 1 lacks stream memory operations\n");
  } else {
    CHECK(probe == CUDA_SUCCESS);
    for (auto mode : {Second::Query, Second::Timed, Second::Poll}) {
      Resources resources;
      void* src;
      {
        MultiStreamMemoryPool pool(Device(Device::Type::kNvidia, 1));
        auto block = pool.allocate_shared(4096, stream);
        src = block.get();
        allocation = src;
        frees = 0;
        CHECK(cudaMemsetAsync(src, 3, 4096, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        resources.hold(std::move(block));
      }
      CHECK(cudaSetDevice(0) == cudaSuccess);
      auto a = queue.submit_async(std::move(resources), [&] {
        CHECK(cudaMemcpyPeerAsync(out, 0, src, 1, 4096, ctx.stream) ==
              cudaSuccess);
      });
      CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
      check_data(out, 3);
      CHECK(frees == 0);
      CHECK(cudaSetDevice(1) == cudaSuccess);
      gate.close_on(stream);
      CHECK(cudaSetDevice(0) == cudaSuccess);
      with_watchdog(gate, [&] {
        if (mode == Second::Timed)
          CHECK(a.wait_for(5ms));
        else if (mode == Second::Query)
          CHECK(a.query());
        else
          queue.poll();
        gate.open();
      });
      int current;
      CHECK(cudaGetDevice(&current) == cudaSuccess && current == 0);
      queue.drain();
      CHECK(cudaGetDevice(&current) == cudaSuccess && current == 0);
      CHECK(cudaSetDevice(1) == cudaSuccess);
      CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
      CHECK(frees == 1);
      std::fprintf(stderr, "peer reclaim passed mode=%d\n", int(mode));
    }
  }
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
  CHECK(cudaFreeHost(host) == cudaSuccess);
  CHECK(cudaSetDevice(0) == cudaSuccess);
}

int thread_count() {
  auto* dir = opendir("/proc/self/task");
  CHECK(dir != nullptr);
  int count = 0;
  while (auto* entry = readdir(dir))
    if (entry->d_name[0] != '.') ++count;
  CHECK(closedir(dir) == 0);
  return count;
}

void sealed(ExecutionContext ctx, Gate start, Gate tail, bool create) {
  auto queue = std::make_unique<CompletionQueue>(ctx);
  Resources prior;
  prior.hold(ctx.workspace(4096));
  queue->submit_async(std::move(prior), [] {}).wait();
  queue->poll();

  int signals = 0;
  Resources first;
  first.hold(std::shared_ptr<void>(nullptr, [&](void*) {
    ++signals;
    tail.open();
  }));
  queue->submit(std::move(first), [&] { start.close_on(ctx.stream); });
  queue->poll();
  CHECK(signals == 0);
  cudaEvent_t marker;
  CHECK(cudaEventCreate(&marker) == cudaSuccess);
  CHECK(cudaEventRecord(marker, ctx.stream) == cudaSuccess);
  auto owner = std::make_shared<int>(0);
  std::weak_ptr<int> unknown = owner;
  Resources second;
  second.hold(std::move(owner));
  queue->submit(std::move(second), [&] { tail.close_on(ctx.stream); });
  start.open();
  CHECK(cudaEventSynchronize(marker) == cudaSuccess);
  CHECK(cudaEventDestroy(marker) == cudaSuccess);
  records = 0;
  fail_create = create;
  fail_record = !create;
  with_watchdog(tail, [&] {
    for (int i = 0; i < 3; ++i) {
      try {
        if (i < 2)
          queue->poll();
        else
          queue->drain();
        CHECK(false);
      } catch (const std::exception&) {
        CHECK(!unknown.expired());
      }
    }
    CHECK(signals == 1);
    queue.reset();
  });
  CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
  CHECK(!fail_create && !fail_record && records == (create ? 0 : 1));
  CHECK(signals == 1 && !unknown.expired());
}

// Run separately because unconfirmed batches are intentionally quarantined.
void failed_batches(ExecutionContext ctx) {
  int baseline = 0;
  for (int i = 0; i <= 6; ++i) {
    std::weak_ptr<int> unconfirmed;
    {
      CompletionQueue queue(ctx);
      Resources ready;
      auto storage = Storage::allocate(ctx.device, 4096);
      allocation = const_cast<void*>(storage.data());
      frees = 0;
      ready.hold(storage);
      storage = Storage::allocate(ctx.device, 0);
      queue.submit_async(std::move(ready), [] {}).wait();
      if (i == 0) {
        queue.drain();
      } else {
        auto owner = std::make_shared<int>(i);
        unconfirmed = owner;
        Resources pending;
        pending.hold(std::move(owner));
        queue.submit(std::move(pending), [] {});
        records = 0;
        fail_record = true;
        for (int attempt = 0; attempt < 3; ++attempt) {
          try {
            if (attempt == 0)
              queue.poll();
            else
              queue.drain();
            CHECK(false);
          } catch (const std::exception&) {
            CHECK(!unconfirmed.expired());
          }
          CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
        }
      }
    }
    if (i == 0)
      baseline = thread_count();
    else
      CHECK(records == 1 && !unconfirmed.expired());
    CHECK(frees == 1);
  }
  auto deadline = std::chrono::steady_clock::now() + 2s;
  while (thread_count() > baseline) {
    CHECK(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(10ms);
  }
}
}  // namespace

int main(int argc, char** argv) {
  set_runtime_device_type(Device::Type::kNvidia);
  CHECK(runtime::SetDevice(0) == runtime::kSuccess);
  ExecutionContext ctx{Device(Device::Type::kNvidia), nullptr, 1};
  CHECK(runtime::StreamCreate(&ctx.stream) == runtime::kSuccess);
  const bool failures =
      argc == 2 && std::strcmp(argv[1], "--failed-batches") == 0;
  if (failures)
    failed_batches(ctx);
  else
    for (auto mode : {Loop::Poll, Loop::Query, Loop::Graph}) bounded(ctx, mode);
  unsigned* host = nullptr;
  CHECK(cudaHostAlloc(&host, 2 * sizeof(unsigned), cudaHostAllocMapped) ==
        cudaSuccess);
  CUdeviceptr gpu;
  CHECK(cuMemHostGetDevicePointer(&gpu, host, 0) == CUDA_SUCCESS);
  Gate start{host, gpu}, tail{host + 1, gpu + sizeof(unsigned)};
  start.open();
  auto probe = cuStreamWaitValue32(ctx.stream, gpu, 1, CU_STREAM_WAIT_VALUE_EQ);
  if (probe == CUDA_ERROR_NOT_SUPPORTED) {
    std::fprintf(stderr, "CUDA stream memory operations unavailable\n");
  } else if (failures) {
    CHECK(probe == CUDA_SUCCESS);
    for (bool create : {false, true}) sealed(ctx, start, tail, create);
  } else {
    CHECK(probe == CUDA_SUCCESS);
    CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
    for (bool pooled : {false, true})
      for (auto mode : {Mode::Query, Mode::Timed, Mode::Wait, Mode::GraphEarly,
                        Mode::GraphLate, Mode::Drain})
        run(ctx, pooled, mode, start, tail);
    for (auto mode :
         {Second::Query, Second::Timed, Second::Wait, Second::Poll,
          Second::Drain, Second::Graph, Second::Transfer, Second::Retired}) {
      consecutive(ctx, mode, start, tail);
      independent(ctx, mode, start, tail);
    }
    consecutive(ctx, Second::Query, start, tail, true);
    independent(ctx, Second::Concurrent, start, tail);
    independent(ctx, Second::Replay, start, tail);
    independent(ctx, Second::OlderReplay, start, tail);
    independent(ctx, Second::DropReplay, start, tail);
    independent(ctx, Second::DropReplayAtPoll, start, tail);
    independent(ctx, Second::PlainTransfer, start, tail);
    independent(ctx, Second::PendingTransfer, start, tail);
    independent(ctx, Second::Throwing, start, tail);
    independent(ctx, Second::PendingThrow, start, tail);
    independent(ctx, Second::External, start, tail);
    for (auto mode :
         {Mixed::DrainSpare, Mixed::Exact, Mixed::Sealed, Mixed::Reuse})
      mixed(ctx, start, tail, mode);
    retention_limit(ctx);
    replay_limit(ctx);
    for (bool pinned : {false, true}) pool_limit(ctx, pinned);
    peer(ctx);
  }
  CHECK(cudaFreeHost(host) == cudaSuccess);
  CHECK(runtime::StreamDestroy(ctx.stream) == runtime::kSuccess);
  return !failures && probe == CUDA_ERROR_NOT_SUPPORTED ? 77 : 0;
}
