#include <cuda.h>
#include <cuda_runtime.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
}  // namespace

// Count successful native frees of the backing allocation, including on
// a cleanup thread. An expired weak_ptr alone cannot detect a leaked cache.
namespace infini::rt::runtime {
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
}  // namespace

int main() {
  set_runtime_device_type(Device::Type::kNvidia);
  CHECK(runtime::SetDevice(0) == runtime::kSuccess);
  ExecutionContext ctx{Device(Device::Type::kNvidia), nullptr, 1};
  CHECK(runtime::StreamCreate(&ctx.stream) == runtime::kSuccess);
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
  }
  CHECK(cudaFreeHost(host) == cudaSuccess);
  CHECK(runtime::StreamDestroy(ctx.stream) == runtime::kSuccess);
  return probe == CUDA_ERROR_NOT_SUPPORTED ? 77 : 0;
}
