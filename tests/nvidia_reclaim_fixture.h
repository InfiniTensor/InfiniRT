#pragma once

// Each test executable owns its dispatch overrides and counters.
#include <cuda.h>
#include <cuda_runtime.h>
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

#include "device_probe.h"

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
Error NativeFree(void* ptr) {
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

Error NativeFreeAsync(void* ptr, Stream stream) {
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

// Only gate-dependent tests require native stream memory operations.
template <class F>
int with_gates(ExecutionContext ctx, F test) {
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
    test(start, tail);
  }
  CHECK(cudaFreeHost(host) == cudaSuccess);
  return probe == CUDA_ERROR_NOT_SUPPORTED ? 77 : 0;
}

template <class F>
int on_device(F run) {
  set_runtime_device_type(Device::Type::kNvidia);
  if (int status = test::ProbeDevices(Device::Type::kNvidia)) return status;
  CHECK(runtime::SetDevice(0) == runtime::kSuccess);
  ExecutionContext ctx{Device(Device::Type::kNvidia), nullptr, 1};
  CHECK(runtime::StreamCreate(&ctx.stream) == runtime::kSuccess);
  int result = run(ctx);
  CHECK(runtime::StreamDestroy(ctx.stream) == runtime::kSuccess);
  return result;
}
}  // namespace
