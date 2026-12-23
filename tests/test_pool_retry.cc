// Inject allocation and cleanup failures into the shared runtime on CUDA.
#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <chrono>
#include <cstdlib>
#include <future>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

#include "device_probe.h"

namespace {
int allocations = 0;
int waits = 0;
bool correct_backend = false;
bool inject = false, fail_get = false, fail_set = false;
int frees = 0;
int free_calls = 0;
enum class Fault { None, Pending, Before, After };
Fault fault = Fault::None;
bool fail_registration = false;
thread_local bool host_oom = false;

using namespace std::chrono_literals;
struct Pause {
  std::promise<void> entered, observed;
  bool timed_out = false;

  void wait() {
    entered.set_value();
    timed_out = observed.get_future().wait_for(5s) != std::future_status::ready;
  }
};
thread_local Pause* pause_free = nullptr;
thread_local Pause* pause_alloc = nullptr;
thread_local Pause* pause_wait = nullptr;
thread_local int wait_countdown = 0;
thread_local bool fail_wait = false;
}  // namespace

void* operator new(std::size_t size) {
  if (!host_oom)
    if (void* p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

namespace infini::rt::runtime {
Error GetDevice(int* index) {
  if (fail_get) {
    fail_get = false;
    fail_set = true;
    return cudaErrorUnknown;
  }
  if (runtime_device_type() == Device::Type::kCpu) {
    *index = 0;
    return kSuccess;
  }
  return cudaGetDevice(index);
}

Error SetDevice(int index) {
  if (fail_set) {
    fail_set = false;
    return cudaErrorUnknown;
  }
  return runtime_device_type() == Device::Type::kCpu ? kSuccess
                                                     : cudaSetDevice(index);
}

Error StreamQuery(Stream) { return cudaErrorNotReady; }

Error PeekAtLastError() {
  return fault == Fault::Pending ? cudaErrorInvalidValue
                                 : cudaPeekAtLastError();
}

Error FreeAsync(void* ptr, Stream stream) {
  if (pause_free) pause_free->wait();
  ++free_calls;
  // The pool sees exactly the same error on either side of the native call.
  auto mode = std::exchange(fault, Fault::None);
  if (mode == Fault::Before) return cudaErrorInvalidValue;
  auto status = cudaFreeAsync(ptr, stream);
  if (status == cudaSuccess) ++frees;
  return mode == Fault::After ? cudaErrorInvalidValue : status;
}

Error MallocAsync(void** ptr, std::size_t size, Stream stream) {
  if (pause_alloc) pause_alloc->wait();
  if (++allocations == 1) {
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  auto status = cudaMallocAsync(ptr, size, stream);
  fail_get = inject && status == cudaSuccess;
  return status;
}

Error StreamWaitEvent(Stream stream, Event event, unsigned flags) {
  ++waits;
  correct_backend = runtime_device_type() == Device::Type::kNvidia;
  if (!correct_backend) return cudaErrorInvalidDevice;
  auto status =
      cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(event), flags);
  if (pause_wait && --wait_countdown == 0) {
    pause_wait->wait();
    if (fail_wait) return cudaErrorInvalidValue;
  }
  // Refuse every host allocation from registration through rollback.
  host_oom = fail_registration && status == cudaSuccess;
  return status;
}
}  // namespace infini::rt::runtime

namespace {
using namespace infini::rt;

// A ready event must release the last pin even while a different block
// in the same live pool is stalled at an SDK entry point.
bool observe_during_sdk(Device gpu, runtime::Stream stream, bool trim,
                        bool query) {
  ReusableMemoryPool pool(gpu);
  CompletionQueue queue({gpu, stream, 1});
  auto* live = pool.allocate(4096);
  pool.begin_pin_mode();
  pool.retain_for_capture(live);
  Resources owners;
  owners.hold(pool.commit_pin_mode());
  if (trim) pool.deallocate(pool.allocate(4096));
  auto done = queue.submit_async(std::move(owners), [] {});
  if (cudaStreamSynchronize(stream) != cudaSuccess || !pool.pinned_bytes())
    return false;

  Pause pause;
  auto entered = pause.entered.get_future();
  const auto before = free_calls;
  std::thread worker([&] {
    DeviceGuard guard(gpu.type(), gpu.index(), true);
    if (trim) {
      pause_free = &pause;
      pool.trim();
    } else {
      pause_alloc = &pause;
      pool.deallocate(pool.allocate(4096));
    }
  });
  bool ok = entered.wait_for(5s) == std::future_status::ready;
  if (ok) {
    ok = (query ? done.query() : done.wait_for(0ns)) && !pool.pinned_bytes();
    // Neither an in-flight allocation nor a detached block is reclaimable.
    pool.trim();
    if (trim) {
      auto* other = pool.allocate(4096);
      pool.deallocate(other);
    }
  }
  pause.observed.set_value();
  worker.join();
  queue.drain();
  pool.deallocate(live);
  return ok && !pause.timed_out && free_calls == before + int(trim);
}

enum class Transfer { Reader, Exclusive, Reuse };

// Pause the last native wait, after the first dependency has already been
// submitted for exclusive transfers. Nothing on the observation path should
// need the worker to return from the SDK.
bool observe_during_handoff(Device gpu, runtime::Stream producer,
                            runtime::Stream reader, runtime::Stream target,
                            Transfer mode, bool query, bool fail) {
  MultiStreamMemoryPool pool(gpu);
  constexpr auto bytes = 131072;
  auto* block = pool.allocate(bytes, producer);
  if (mode != Transfer::Reader) pool.record_use(block, reader);
  if (mode == Transfer::Reuse) pool.release(block);

  CompletionQueue queue({gpu, reader, 1});
  Resources owners;
  auto owner = pool.allocate_shared(4096, reader);
  auto* expected = owner.get();
  owners.hold(std::move(owner));
  auto done = queue.submit_async(std::move(owners), [] {});
  if (cudaStreamSynchronize(reader) != cudaSuccess) return false;

  Pause pause;
  auto entered = pause.entered.get_future();
  bool transferred = false;
  std::thread worker([&] {
    DeviceGuard guard(gpu.type(), gpu.index(), true);
    pause_wait = &pause;
    wait_countdown = mode == Transfer::Reader ? 1 : 2;
    fail_wait = fail;
    try {
      if (mode == Transfer::Reader)
        pool.record_use(block, target);
      else if (mode == Transfer::Exclusive)
        pool.acquire(block, target);
      else if (pool.allocate(bytes, target) != block)
        return;
      transferred = true;
    } catch (const std::runtime_error&) {
      if (!fail) throw;
    }
  });
  bool ok = entered.wait_for(5s) == std::future_status::ready;
  if (ok) {
    ok = query ? done.query() : done.wait_for(0ns);
    auto* other = pool.allocate(4096, reader);
    ok &= other == expected;
    pool.release(other);
    // Even the last release of the busy node must leave it pinned.
    if (mode != Transfer::Reuse) pool.release(block);
    const int before = free_calls;
    pool.trim();
    ok &= free_calls == before + 1;
  }
  pause.observed.set_value();
  worker.join();
  queue.drain();
  if (!ok || pause.timed_out || transferred == fail) return false;

  if (mode == Transfer::Reuse && transferred) pool.release(block);
  // A failed reader adds no dependency. A failed join retains both old
  // dependencies. Successful exclusive ownership needs no further waits.
  const int before = waits;
  const bool registering = mode == Transfer::Reader;
  auto* next = pool.allocate(bytes, registering ? producer : target);
  const int expected_waits = registering ? int(!fail) : (fail ? 2 : 0);
  ok = next == block && waits == before + expected_waits;
  pool.release(next);
  pool.trim();
  return ok;
}

template <class Pool>
bool trim_fails(Pool& pool) {
  try {
    pool.trim();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

template <class Pool, class Retire>
bool test_free(Device device, Retire retire, std::size_t bytes) {
  for (auto mode : {Fault::Pending, Fault::Before, Fault::After}) {
    const int calls = free_calls, done = frees;
    std::byte* ptr;
    {
      Pool pool(device);
      ptr = retire(pool);
      fault = mode;
      if (!trim_fails(pool)) return false;
      auto diag = pool.free_diagnostics();
      if (mode == Fault::Pending) {
        if (fault != mode || free_calls != calls || diag.ambiguous_blocks)
          return false;
        fault = Fault::None;
        pool.trim();
      } else {
        if (diag.ambiguous_blocks != 1 || diag.ambiguous_bytes != bytes ||
            diag.last_error != cudaErrorInvalidValue || !trim_fails(pool))
          return false;
      }
    }
    if (free_calls != calls + 1 || frees != done + (mode != Fault::Before))
      return false;
    // Only the injector knows the pointer wasn't consumed. The pool stream
    // has been synchronized and destroyed, so release this test block now.
    if (mode == Fault::Before && cudaFree(ptr) != cudaSuccess) return false;
  }
  return true;
}
}  // namespace

int main() {
  using namespace infini::rt;
  Device gpu{Device::Type::kNvidia, 0};
  if (int status = test::ProbeDevices(gpu.type())) return status;
  DeviceGuard guard(gpu.type(), 0, true);
  ReusableMemoryPool pool(gpu);
  runtime::Stream consumer{};
  if (cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking) !=
      cudaSuccess)
    return 1;
  auto* ptr = pool.allocate_on_stream(
      4096, consumer, [] { set_runtime_device_type(Device::Type::kCpu); });
  if (allocations != 2 || waits != 1 || !correct_backend) return 2;
  if (cudaMemsetAsync(ptr, 1, 4096, consumer) != cudaSuccess ||
      cudaStreamSynchronize(consumer) != cudaSuccess)
    return 3;
  pool.deallocate(ptr);
  pool.trim();
  if (frees != 1) return 5;
  // Fail device selection after allocation, before the readiness event.
  inject = true;
  try {
    (void)pool.allocate_on_stream(4096, consumer);
    return 6;
  } catch (const std::runtime_error&) {
  }
  inject = false;
  if (allocations != 3 || fail_get || fail_set) return 7;
  pool.trim();
  if (frees != 2) return 8;
  ptr = pool.allocate_on_stream(4096, consumer);
  if (cudaStreamSynchronize(consumer) != cudaSuccess) return 9;
  pool.deallocate(ptr);
  pool.trim();
  if (allocations != 4 || frees != 3) return 10;
  {
    MultiStreamMemoryPool multi(gpu);
    fail_registration = true;
    try {
      (void)multi.allocate(4096, consumer);
      return 11;
    } catch (const std::bad_alloc&) {
      host_oom = fail_registration = false;
    }
    multi.trim();
    if (allocations != 5 || frees != 4) return 12;
  }
  for (bool exact : {false, true}) {
    if (!test_free<ReusableMemoryPool>(
            gpu,
            [exact](auto& p) {
              auto* data = exact ? p.allocate_exact(4096) : p.allocate(4096);
              p.deallocate(data);
              return data;
            },
            exact ? 4096 : 32768))
      return 13;
  }
  if (!test_free<MultiStreamMemoryPool>(
          gpu,
          [consumer](auto& p) {
            auto* data = p.allocate(4096, consumer);
            p.release(data);
            return data;
          },
          32768))
    return 14;
  for (bool trim : {false, true})
    for (bool query : {false, true})
      if (!observe_during_sdk(gpu, consumer, trim, query)) return 15;
  runtime::Stream producer{}, target{};
  if (cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking) !=
          cudaSuccess ||
      cudaStreamCreateWithFlags(&target, cudaStreamNonBlocking) != cudaSuccess)
    return 16;
  for (auto mode : {Transfer::Reader, Transfer::Exclusive, Transfer::Reuse})
    for (bool query : {false, true})
      for (bool fail : {false, true})
        if (!observe_during_handoff(gpu, producer, consumer, target, mode,
                                    query, fail))
          return 17;
  if (cudaStreamDestroy(target) != cudaSuccess ||
      cudaStreamDestroy(producer) != cudaSuccess)
    return 18;
  return cudaStreamDestroy(consumer) == cudaSuccess ? 0 : 4;
}
