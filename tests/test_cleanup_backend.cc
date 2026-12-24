#include <cuda_runtime.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>

#include "device_probe.h"

namespace {
using namespace infini::rt;
using namespace std::chrono_literals;
constexpr auto gpu = Device::Type::kNvidia;

void check(bool ok, int line) {
  if (ok) return;
  std::fprintf(stderr, "cleanup backend check failed at line %d\n", line);
  std::abort();
}
#define CHECK(expr) check((expr), __LINE__)

std::atomic<bool> entered{false}, hold{false};
std::atomic<const void*> allocation{nullptr};
std::atomic<runtime::Event> watched{nullptr};
std::atomic<int> events{0}, graphs{0}, execs{0};
thread_local bool watch = false, fail = false;
thread_local const void* ambiguous = nullptr;
thread_local int attempts = 0;
thread_local unsigned graph_errors = 0;

cudaError_t after_free(void* ptr, cudaError_t status) {
  if (!ptr || ptr != ambiguous) return status;
  CHECK(status == cudaSuccess && ++attempts == 1);
  return cudaErrorInvalidValue;
}

void check_device() {
  CHECK(runtime_device_type() == gpu);
  int index = -1;
  CHECK(cudaGetDevice(&index) == cudaSuccess && index == 0);
}

void await(const std::atomic<bool>& flag, bool target) {
  const auto limit = std::chrono::steady_clock::now() + 5s;
  while (flag.load() != target) {
    CHECK(std::chrono::steady_clock::now() < limit);
    std::this_thread::yield();
  }
}
}  // namespace

// Intercept dispatch before a wrong backend can delete a native event as
// a CPU timestamp. The SDK still creates, records and destroys each handle.
namespace infini::rt::runtime {
Error NativeFree(void* ptr) {
  if (ptr && ptr == allocation.load()) {
    entered = true;
    await(hold, false);
  }
  return after_free(ptr, cudaFree(ptr));
}

Error NativeFreeAsync(void* ptr, Stream stream) {
  return after_free(ptr, cudaFreeAsync(ptr, stream));
}

Error EventRecord(Event event, Stream stream) {
  if (std::exchange(fail, false)) return cudaErrorMemoryAllocation;
  if (watch) watched = event;
  return cudaEventRecord(reinterpret_cast<cudaEvent_t>(event), stream);
}

Error EventDestroy(Event event) {
  check_device();
  if (event == watched.load()) ++events;
  return cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event));
}

Error GraphExecDestroy(GraphExec exec) {
  check_device();
  ++execs;
  const auto status =
      cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec));
  CHECK(status == cudaSuccess);
  return graph_errors & 1 ? cudaErrorInvalidValue : status;
}

Error GraphDestroy(Graph graph) {
  check_device();
  ++graphs;
  const auto status = cudaGraphDestroy(reinterpret_cast<cudaGraph_t>(graph));
  CHECK(status == cudaSuccess);
  return graph_errors & 2 ? cudaErrorInvalidResourceHandle : status;
}
}  // namespace infini::rt::runtime

namespace {
enum class Source { Storage, Lease, Cache };

// The SDK consumes the address, then reports an ambiguous error. Even on
// failure the queue must never attempt a second free of the same pointer.
void cleanup_failure(ExecutionContext ctx, Source source) {
  CompletionQueue queue(ctx);
  Resources resources;
  attempts = 0;
  if (source == Source::Storage) {
    auto block = ctx.workspace(4096);
    ambiguous = block.data();
    resources.hold(block);
  } else if (source == Source::Lease) {
    ReusableMemoryPool pool(ctx.device, MemoryPoolPolicy::OnDemand);
    auto* ptr = pool.allocate(4096);
    ambiguous = ptr;
    pool.begin_pin_mode();
    pool.retain_for_capture(ptr);
    resources.hold(pool.commit_pin_mode());
    pool.deallocate(ptr);
  } else {
    MultiStreamMemoryPool pool(ctx.device,
                               {infini::rt::MemoryPoolPolicy::OnDemand});
    auto ptr = pool.allocate_shared(4096, ctx.stream);
    ambiguous = ptr.get();
    resources.hold(ptr);
  }
  auto done = queue.submit_async(std::move(resources), [] {});
  done.wait();
  CHECK(!attempts);
  try {
    queue.drain();
    CHECK(false);
  } catch (const std::runtime_error&) {
    CHECK(attempts == 1 && done.query());
  }
  queue.drain();
  CHECK(attempts == 1);
  ambiguous = nullptr;
}

void graph_failure(ExecutionContext ctx, unsigned errors) {
  CompletionQueue q(ctx);
  auto data = ctx.workspace(4096);
  auto graph = CapturedGraph::capture(ctx, {}, [&] {
    CHECK(cudaMemsetAsync(const_cast<void*>(data.data()), 1, 4096,
                          ctx.stream) == cudaSuccess);
  });
  execs = graphs = 0;
  graph_errors = errors;
  auto done = graph.release_async(q);
  CHECK(done.query());
  try {
    q.drain();
    CHECK(false);
  } catch (const std::runtime_error&) {
    CHECK(execs == 1 && graphs == 1);
  }
  q.drain();
  CHECK(done.query() && execs == 1 && graphs == 1);
  graph_errors = 0;
}

void run(ExecutionContext ctx, Device::Type caller, bool error) {
  CompletionQueue peer(ctx);
  Resources retired;
  {
    auto block = ctx.workspace(8192);
    allocation = block.data();
    retired.hold(block);
  }
  peer.submit_async(std::move(retired), [] {}).wait();
  peer.poll();
  auto queue = std::make_unique<CompletionQueue>(ctx);
  auto data = ctx.workspace(4096);
  Resources inputs;
  inputs.hold(data);
  auto graph = CapturedGraph::capture(ctx, std::move(inputs), [&] {
    CHECK(cudaMemsetAsync(const_cast<void*>(data.data()), 1, 4096,
                          ctx.stream) == cudaSuccess);
  });
  events = graphs = execs = 0;
  Resources pending;
  auto token = std::make_shared<int>(0);
  std::weak_ptr<int> unconfirmed = token;
  pending.hold(std::move(token));
  queue->submit(std::move(pending), [] {});
  watch = true;
  auto done = queue->submit_async({}, [] {});
  watch = false;
  CHECK(watched.load());
  entered = false;
  hold = true;
  std::thread cleanup([&] {
    set_runtime_device_type(gpu);
    CHECK(runtime::SetDevice(0) == runtime::kSuccess);
    peer.drain();
  });
  await(entered, true);
  done.wait();
  CHECK(graph.release_async(*queue).query());
  CHECK(!events && !graphs && !execs);
  hold = false;
  cleanup.join();
  allocation = nullptr;

  if (!error) {
    graph_errors = 3;
    try {
      queue->drain();
      CHECK(false);
    } catch (const std::runtime_error&) {
      CHECK(graphs == 1 && execs == 1);
    }
    graph_errors = 0;
    queue->drain();
  }
  // A failed seal unwinds the queue's device scope before quarantine.
  // Its confirmed handles still belong to the original GPU.
  fail = error;
  set_runtime_device_type(caller);
  queue.reset();
  CHECK(runtime_device_type() == caller && !fail);
  CHECK(unconfirmed.expired() == !error);
  CHECK(events == 1 && graphs == 1 && execs == 1);
  watched = nullptr;
  set_runtime_device_type(gpu);
}
}  // namespace

int main() {
  if (int status = test::ProbeDevices(gpu)) return status;
  set_runtime_device_type(gpu);
  CHECK(runtime::SetDevice(0) == runtime::kSuccess);
  ExecutionContext ctx{Device(gpu), nullptr, 1};
  CHECK(runtime::StreamCreate(&ctx.stream) == runtime::kSuccess);
  for (auto source : {Source::Storage, Source::Lease, Source::Cache})
    cleanup_failure(ctx, source);
  for (unsigned errors : {1u, 2u, 3u}) graph_failure(ctx, errors);
  run(ctx, Device::Type::kCpu, false);
  run(ctx, gpu, true);
  run(ctx, Device::Type::kCpu, true);
  CHECK(runtime::StreamDestroy(ctx.stream) == runtime::kSuccess);
}
