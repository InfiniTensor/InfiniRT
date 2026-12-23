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
std::atomic<void*> allocation{nullptr};
std::atomic<bool> fail_record{false};
std::atomic<int> records{0};
}  // namespace

namespace infini::rt::runtime {
Error EventRecord(Event event, Stream stream) {
  ++records;
  if (fail_record.exchange(false)) return cudaErrorInvalidValue;
  return cudaEventRecord(reinterpret_cast<cudaEvent_t>(event), stream);
}

// An expired weak_ptr alone cannot detect a leaked backing allocation.
Error Free(void* ptr) {
  bool tracked = ptr == allocation.load();
  auto result = cudaFree(ptr);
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

enum class Second { Query, Timed, Wait, Poll, Drain, Graph, Transfer, Retired };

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
  if (argc == 2 && std::strcmp(argv[1], "--failed-batches") == 0) {
    failed_batches(ctx);
    CHECK(runtime::StreamDestroy(ctx.stream) == runtime::kSuccess);
    return 0;
  }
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
  } else {
    CHECK(probe == CUDA_SUCCESS);
    CHECK(cudaStreamSynchronize(ctx.stream) == cudaSuccess);
    for (bool pooled : {false, true})
      for (auto mode : {Mode::Query, Mode::Timed, Mode::Wait, Mode::GraphEarly,
                        Mode::GraphLate, Mode::Drain})
        run(ctx, pooled, mode, start, tail);
    for (auto mode :
         {Second::Query, Second::Timed, Second::Wait, Second::Poll,
          Second::Drain, Second::Graph, Second::Transfer, Second::Retired})
      consecutive(ctx, mode, start, tail);
    consecutive(ctx, Second::Query, start, tail, true);
    peer(ctx);
  }
  CHECK(cudaFreeHost(host) == cudaSuccess);
  CHECK(runtime::StreamDestroy(ctx.stream) == runtime::kSuccess);
  return probe == CUDA_ERROR_NOT_SUPPORTED ? 77 : 0;
}
