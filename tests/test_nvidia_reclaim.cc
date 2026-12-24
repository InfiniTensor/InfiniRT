#include "../src/reclamation.h"
#include "nvidia_reclaim_fixture.h"

#include <optional>

namespace infini::rt::runtime {
static std::atomic<unsigned> launches{0};
Error GraphLaunch(GraphExec exec, Stream stream) {
  ++launches;
  return cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), stream);
}
}  // namespace infini::rt::runtime

namespace {
enum class Mode { Query, Timed, Wait, GraphEarly, GraphLate, Drain };

void run(ExecutionContext ctx, bool pooled, Mode mode, Gate start, Gate tail) {
  std::fprintf(stderr, "pooled=%d mode=%d\n", pooled, int(mode));
  CompletionQueue queue(ctx);
  Resources resources;
  void* data;
  if (pooled) {
    MultiStreamMemoryPool pool(ctx.device,
                               {infini::rt::MemoryPoolPolicy::OnDemand});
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
                 std::optional<MemoryPoolPolicy> pin_policy = {}) {
  std::fprintf(stderr, "second=%d pin_policy=%d\n", int(mode),
               pin_policy ? int(*pin_policy) : -1);
  CompletionQueue queue(ctx), other(ctx);
  Resources first;
  std::unique_ptr<ReusableMemoryPool> pool;
  std::byte* data;
  if (pin_policy) {
    pool = std::make_unique<ReusableMemoryPool>(ctx.device, *pin_policy);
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
    using detail::ReplayBacklogFull;
    const auto before = runtime::launches.load();
    for (std::size_t i = 0; i < ReplayBacklogFull::limit; ++i)
      graph.launch_async(other).wait();
    CHECK(created - events == ReplayBacklogFull::limit);
    try {
      (void)graph.launch_async(other);
      CHECK(false);
    } catch (const ReplayBacklogFull&) {
      CHECK(runtime::launches == before + ReplayBacklogFull::limit);
    }
    hold_free = false;
    cleanup.join();
    graph.launch_async(other).wait();
    CHECK(runtime::launches == before + ReplayBacklogFull::limit + 1);
    CHECK(created == events);
    check_data(dst, 9);
  }
  CHECK(runtime::StreamDestroy(other.stream) == runtime::kSuccess);
}

void pool_limit(ExecutionContext ctx,
                std::optional<MemoryPoolPolicy> pin_policy = {}) {
  CompletionQueue queue(ctx, 256, 1024);
  Resources resources;
  if (pin_policy) {
    ReusableMemoryPool pool(ctx.device, *pin_policy);
    auto* data = pool.allocate(4096);
    allocation = data;
    frees = 0;
    pool.begin_pin_mode();
    pool.retain_for_capture(data);
    resources.hold(pool.commit_pin_mode());
    CHECK(cudaStreamSynchronize(pool.stream()) == cudaSuccess);
    pool.deallocate(data);
  } else {
    MultiStreamMemoryPool pool(ctx.device,
                               {infini::rt::MemoryPoolPolicy::OnDemand});
    auto block = pool.allocate_shared(4096, ctx.stream);
    resources.hold(Storage::import(ctx.device, block.get(), 4096, block,
                                   MemoryKind::Device));
  }
  queue.submit_async(std::move(resources), [] {}).wait();
  queue.poll();
  if (pin_policy) CHECK(frees == 0);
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
  if (pin_policy) CHECK(frees == 1);
}

void direct_graph_pin(ExecutionContext ctx) {
  CompletionQueue queue(ctx);
  {
    ReusableMemoryPool pool(ctx.device, MemoryPoolPolicy::Direct);
    auto* data = pool.allocate(4096);
    allocation = data;
    frees = 0;
    pool.begin_pin_mode();
    pool.retain_for_capture(data);
    Resources inputs;
    inputs.hold(pool.commit_pin_mode());
    pool.deallocate(data);
    auto graph = CapturedGraph::capture(ctx, std::move(inputs), [&] {
      CHECK(cudaMemsetAsync(data, 7, 4096, ctx.stream) == cudaSuccess);
    });
    graph.launch_async(ctx).wait();
    check_data(data, 7);
    graph.release_async(queue).wait();
    CHECK(pool.pinned_bytes() == 0);
  }
  // The pool can disappear outside the observer, before the graph's queue
  // drains. Reordering the queue's cleanup list alone cannot protect it.
  CHECK(frees == 0);
  queue.drain();
  CHECK(frees == 1);
}

void direct_capture_release(ExecutionContext ctx) {
  auto pool = std::make_unique<ReusableMemoryPool>(ctx.device,
                                                   MemoryPoolPolicy::Direct);
  auto* data = pool->allocate(4096);
  allocation = data;
  frees = 0;
  auto graph = CapturedGraph::capture(ctx, {}, [&] {
    pool->deallocate(data);
    pool.reset();
    CHECK(frees == 0);
  });
  CHECK(frees == 1);
}

int peer(ExecutionContext ctx) {
  int count;
  CHECK(cudaGetDeviceCount(&count) == cudaSuccess);
  if (count < 2) {
    std::fprintf(stderr, "peer reclaim requires two visible devices\n");
    return 77;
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
        MultiStreamMemoryPool pool(Device(Device::Type::kNvidia, 1),
                                   {infini::rt::MemoryPoolPolicy::OnDemand});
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
  // The final reference can also be hidden in an opaque peer owner.
  // Retire it on its allocation device without synchronizing at observation.
  Resources peer_storage;
  {
    auto peer = Storage::allocate(Device(Device::Type::kNvidia, 1), 4096);
    allocation = const_cast<void*>(peer.data());
    frees = 0;
    peer_storage.hold(std::make_shared<Storage>(peer));
  }
  CHECK(cudaSetDevice(0) == cudaSuccess);
  queue.submit_async(std::move(peer_storage), [] {}).wait();
  CHECK(frees == 0);
  queue.drain();
  CHECK(frees == 1);
  CHECK(cudaSetDevice(1) == cudaSuccess);
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
  CHECK(cudaFreeHost(host) == cudaSuccess);
  CHECK(cudaSetDevice(0) == cudaSuccess);
  return probe == CUDA_ERROR_NOT_SUPPORTED ? 77 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  return on_device([&](ExecutionContext ctx) {
    if (argc == 2 && std::strcmp(argv[1], "--peer") == 0) return peer(ctx);
    pool_limit(ctx);
    pool_limit(ctx, MemoryPoolPolicy::OnDemand);
    pool_limit(ctx, MemoryPoolPolicy::Direct);
    direct_graph_pin(ctx);
    direct_capture_release(ctx);
    for (auto mode : {Loop::Poll, Loop::Query, Loop::Graph}) bounded(ctx, mode);
    return with_gates(ctx, [&](Gate start, Gate tail) {
      for (bool pooled : {false, true})
        for (auto mode : {Mode::Query, Mode::Timed, Mode::Wait,
                          Mode::GraphEarly, Mode::GraphLate, Mode::Drain})
          run(ctx, pooled, mode, start, tail);
      for (auto mode :
           {Second::Query, Second::Timed, Second::Wait, Second::Poll,
            Second::Drain, Second::Graph, Second::Transfer, Second::Retired}) {
        consecutive(ctx, mode, start, tail);
        independent(ctx, mode, start, tail);
      }
      for (auto policy : {MemoryPoolPolicy::OnDemand, MemoryPoolPolicy::Direct})
        consecutive(ctx, Second::Query, start, tail, policy);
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
    });
  });
}
