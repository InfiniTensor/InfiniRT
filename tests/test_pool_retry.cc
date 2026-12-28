// Inject allocation and cleanup failures into the shared runtime on CUDA.
#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/stream_memory_pool.h>

#ifdef INFINI_RT_TEST_CUDA_DRIVER
#include <cuda.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <new>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

#include "device_probe.h"

namespace {
int allocations = 0;
int waits = 0;
thread_local int fail_wait_at = 0, fail_sync_at = 0;
bool fail_growth = false;
thread_local bool fail_context = false;
bool correct_backend = false;
bool inject = false, fail_get = false, fail_set = false;
int frees = 0;
int free_calls = 0;
bool bounded = false;
void* held_segment = nullptr;
cudaError_t forced_error = cudaSuccess;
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
enum class EventFault { None, Create, Record };
thread_local EventFault event_fault = EventFault::None;
thread_local Pause* pause_create = nullptr;
thread_local infini::rt::MultiStreamMemoryPool* recursive_pool = nullptr;
thread_local bool recursive_rejected = false;
infini::rt::runtime::Stream retiring_stream{};
std::atomic<bool> retired{false}, late_use{false};
thread_local infini::rt::runtime::Stream fail_sync{};
thread_local void* watched_direct = nullptr;
thread_local int direct_calls = 0;
thread_local bool ambiguous_direct = false;
}  // namespace

void* operator new(std::size_t size) {
  if (!host_oom)
    if (void* p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

namespace infini::rt::runtime {
thread_local bool fail_lookup = false;
Error StreamCreate(Stream* s) {
  fail_lookup = std::exchange(fail_context, false);
  return cudaStreamCreate(s);
}

Error GetDevice(int* index) {
  if (std::exchange(fail_lookup, false)) return cudaErrorUnknown;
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

// Inject failure at the device selection used by temporary resource guards.
Error generated_detail::NativeSetDevice(int index) {
  if (fail_set) {
    fail_set = false;
    return cudaErrorUnknown;
  }
  return runtime_device_type() == Device::Type::kCpu ? kSuccess
                                                     : cudaSetDevice(index);
}

Error StreamQuery(Stream stream) {
  if (retired && stream == retiring_stream) late_use = true;
  return cudaErrorNotReady;
}

Error EventCreate(Event* event) {
  if (auto* pause = std::exchange(pause_create, nullptr)) {
    try {
      recursive_pool->retire_stream(retiring_stream);
    } catch (const std::logic_error&) {
      recursive_rejected = true;
    }
    pause->wait();
    if (event_fault == EventFault::Create) return cudaErrorInvalidValue;
  }
  using Backend = generated_detail::DefaultErrorRuntime;
  return Backend::EventCreate(reinterpret_cast<Backend::Event*>(event));
}

Error EventRecord(Event event, Stream stream) {
  if (retired && stream == retiring_stream) late_use = true;
  if (event_fault == EventFault::Record) return cudaErrorInvalidValue;
  return cudaEventRecord(reinterpret_cast<cudaEvent_t>(event), stream);
}

Error StreamSynchronize(Stream stream) {
  if (fail_sync_at && !--fail_sync_at) return cudaErrorInvalidValue;
  if (retired && stream == retiring_stream) late_use = true;
  if (fail_sync && stream == fail_sync) {
    fail_sync = {};
    return cudaErrorInvalidValue;
  }
  return cudaStreamSynchronize(stream);
}

Error NativeFree(void* ptr) {
  if (ptr && ptr == watched_direct) {
    if (++direct_calls != 1) std::abort();
    const auto status = cudaFree(ptr);
    return ambiguous_direct && status == cudaSuccess ? cudaErrorInvalidValue
                                                     : status;
  }
  return cudaFree(ptr);
}

Error PeekAtLastError() {
  return fault == Fault::Pending ? cudaErrorInvalidValue
                                 : cudaPeekAtLastError();
}

Error NativeFreeAsync(void* ptr, Stream stream) {
  if (bounded && (!ptr || ptr != std::exchange(held_segment, nullptr)))
    std::abort();
  if (pause_free) pause_free->wait();
  ++free_calls;
  // The pool sees exactly the same error on either side of the native call.
  auto mode = std::exchange(fault, Fault::None);
  if (mode == Fault::Before) return cudaErrorInvalidValue;
  auto status = cudaFreeAsync(ptr, stream);
  if (status == cudaSuccess) ++frees;
  return mode == Fault::After ? cudaErrorInvalidValue : status;
}

Error NativeMallocAsync(void** ptr, std::size_t size, Stream stream) {
  if (bounded) {
    ++allocations;
    *ptr = nullptr;
    if (forced_error != cudaSuccess) return forced_error;
    if (held_segment) return cudaErrorMemoryAllocation;
    const auto status = cudaMallocAsync(ptr, size, stream);
    if (status == cudaSuccess) held_segment = *ptr;
    return status;
  }
  if (pause_alloc) pause_alloc->wait();
  if (++allocations == 1 || std::exchange(fail_growth, false)) {
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  auto status = cudaMallocAsync(ptr, size, stream);
  fail_get = inject && status == cudaSuccess;
  return status;
}

Error StreamWaitEvent(Stream stream, Event event, unsigned flags) {
  ++waits;
  if (fail_wait_at == waits) return cudaErrorInvalidValue;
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
  StreamMemoryPool pool(gpu, MemoryPoolPolicy::OnDemand);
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
                            Transfer mode, bool query, bool fail,
                            MemoryPoolPolicy policy) {
  constexpr auto bytes = 131072;
  MultiStreamMemoryPool pool(gpu, {policy, bytes + 4096});
  auto* block = pool.allocate(bytes, producer);
  if (mode != Transfer::Reader) pool.record_use(block, reader);

  CompletionQueue queue({gpu, reader, 1});
  Resources owners;
  // Keep distinct backing while preparing the independent observer.
  // Otherwise OnDemand may split the very block under test.
  auto owner = pool.allocate_shared(4096, reader);
  if (mode == Transfer::Reuse) pool.release(block);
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
    ok &= free_calls == before + int(policy == MemoryPoolPolicy::OnDemand);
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

bool retirement_rejected(MultiStreamMemoryPool& pool, runtime::Stream stream) {
  try {
    pool.retire_stream(stream);
  } catch (const std::logic_error&) {
    return true;
  }
  return false;
}

// Pause after removing a source from the idle index, before recording its
// dependency. A trim can pass the worker. Retirement must also account for
// the source if the worker republishes it after a failed event operation.
bool retire_during_handoff(Device gpu, runtime::Stream producer,
                           runtime::Stream target, MemoryPoolPolicy policy,
                           EventFault failure) {
  MemoryPoolOptions options{policy, 512};
  options.reuse = StreamReuse::AllowHandoff;
  MultiStreamMemoryPool pool(gpu, options);
  auto* p = pool.allocate(256, producer);
  auto* probe = pool.allocate(256, target);
  if (!retirement_rejected(pool, producer)) return false;
  // Discard warm dependency events so this case exercises creation.
  pool.trim();
  pool.release(p);
  retiring_stream = producer;
  late_use = retired = false;
  Pause pause;
  auto entered = pause.entered.get_future();
  bool transferred = false, reentry = false;
  std::thread worker([&] {
    DeviceGuard guard(gpu.type(), gpu.index(), true);
    pause_create = &pause;
    recursive_pool = &pool;
    event_fault = failure;
    try {
      auto* next = pool.allocate(256, target);
      transferred = next == p;
      pool.release(next);
    } catch (const std::runtime_error&) {
      if (failure == EventFault::None) throw;
    }
    reentry = recursive_rejected;
  });
  const bool paused = entered.wait_for(5s) == std::future_status::ready;
  pool.trim();
  std::thread stopper([&] {
    DeviceGuard guard(gpu.type(), gpu.index(), true);
    pool.retire_stream(producer);
    retired = true;
  });
  bool closed = false;
  const auto end = std::chrono::steady_clock::now() + 3s;
  while (!retired && std::chrono::steady_clock::now() < end) {
    try {
      pool.acquire(probe, target);
    } catch (const std::logic_error&) {
      closed = true;
      break;
    }
    std::this_thread::yield();
  }
  pause.observed.set_value();
  worker.join();
  stopper.join();
  pool.release(pool.allocate(256, target));
  pool.release(probe);
  pool.trim();
  retired = false;
  return paused && !pause.timed_out && closed && reentry && !late_use &&
         transferred == (failure == EventFault::None);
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

enum class DirectFault { Producer, Reader, Device, Free };

bool retry_direct(Device gpu, runtime::Stream producer, runtime::Stream reader,
                  DirectFault failure) {
  direct_calls = 0;
  {
    MultiStreamMemoryPool pool(gpu, {MemoryPoolPolicy::Direct});
    auto* ptr = pool.allocate(4096, producer);
    pool.record_use(ptr, reader);
    if (!retirement_rejected(pool, reader)) return false;
    watched_direct = ptr;
    if (failure == DirectFault::Device) fail_get = true;
    if (failure == DirectFault::Producer) fail_sync = producer;
    if (failure == DirectFault::Reader) fail_sync = reader;
    ambiguous_direct = failure == DirectFault::Free;
    pool.release(ptr);
    auto diag = pool.free_diagnostics();
    if (fail_get || fail_set || fail_sync || pool.stats().active_allocations)
      return false;
    if (ambiguous_direct) {
      if (direct_calls != 1 || diag.ambiguous_blocks != 1 ||
          diag.ambiguous_bytes != 4096 ||
          diag.last_error != cudaErrorInvalidValue)
        return false;
    } else {
      if (direct_calls || diag.ambiguous_blocks) return false;
      fail_sync = reader;
      if (!trim_fails(pool) || fail_sync || direct_calls ||
          pool.free_diagnostics().ambiguous_blocks)
        return false;
    }
    pool.trim();
    pool.trim();
    pool.retire_stream(reader);
  }
  watched_direct = nullptr;
  ambiguous_direct = false;
  return direct_calls == 1;
}

bool deferred_direct(Device gpu, runtime::Stream stream, bool drop_pool) {
  direct_calls = 0;
  {
    CompletionQueue queue({gpu, stream, 1});
    auto pool = std::make_unique<MultiStreamMemoryPool>(
        gpu, MemoryPoolOptions{MemoryPoolPolicy::Direct});
    auto owner = pool->allocate_shared(4096, stream);
    watched_direct = owner.get();
    Resources resources;
    resources.hold(std::move(owner));
    if (drop_pool) pool.reset();
    auto done = queue.submit_async(std::move(resources), [] {});
    done.wait();
    if (direct_calls || (pool && !retirement_rejected(*pool, stream)))
      return false;
    fail_sync = stream;
    try {
      queue.drain();
      return false;
    } catch (const std::runtime_error&) {
      if (fail_sync) return false;
    }
    if (pool) {
      if (direct_calls || pool->free_diagnostics().ambiguous_blocks)
        return false;
      pool->retire_stream(stream);
      pool->trim();
    }
    queue.drain();
  }
  watched_direct = nullptr;
  return direct_calls == 1;
}

bool joined_run(Device gpu, runtime::Stream a, runtime::Stream b,
                runtime::Stream c) {
  constexpr int count = 512, capacity = count * 256;
  MultiStreamMemoryPool pool(gpu, {MemoryPoolPolicy::Arena, capacity});
  std::byte* blocks[count];
  for (int i = 0; i < count; ++i) {
    auto stream = i % 2 ? a : b;
    blocks[i] = pool.allocate(256, stream);
    if (cudaMemsetAsync(blocks[i], i % 251, 256, stream) != cudaSuccess)
      return false;
    if (i % 4 == 0) pool.record_use(blocks[i], a);
  }
  for (auto* ptr : blocks) pool.release(ptr);
  fail_wait_at = waits + 2;
  try {
    pool.allocate(capacity, c);
    return false;
  } catch (const std::runtime_error&) {
    if (waits != fail_wait_at || pool.stats().largest_free != capacity ||
        pool.stats().free_bytes != capacity)
      return false;
  }
  auto before = waits;
  auto* ptr = pool.allocate(capacity, c);
  if (ptr != blocks[0] || waits != before + 2) return false;
  unsigned char data[capacity];
  if (cudaMemcpyAsync(data, ptr, capacity, cudaMemcpyDeviceToHost, c) !=
          cudaSuccess ||
      cudaStreamSynchronize(c) != cudaSuccess)
    return false;
  for (int i = 0; i < capacity; ++i)
    if (data[i] != i / 256 % 251) return false;
  pool.release(ptr);
  return true;
}

bool retry_arena(Device gpu, runtime::Stream stream) {
  MemoryPoolOptions opts{MemoryPoolPolicy::Arena, 4096};
  opts.device_budget_bytes = opts.capacity_bytes;
  int before = free_calls;
  fail_sync_at = 1;  // Failure during construction, before publication.
  try {
    MultiStreamMemoryPool incomplete(gpu, opts);
    return false;
  } catch (const std::runtime_error&) {
  }
  if (free_calls != before + 1) return false;
  for (int fence : {1, 2}) {
    before = free_calls;
    {
      MultiStreamMemoryPool pool(gpu, opts);
      fail_sync_at = fence;
    }
    if (free_calls != before + fence - 1) return false;
    // Even a second failed fence cannot admit a new backing.
    int allocated = allocations;
    fail_sync_at = 1;
    try {
      MultiStreamMemoryPool premature(gpu, opts);
      return false;
    } catch (const std::runtime_error&) {
    }
    if (allocated != allocations || free_calls != before + fence - 1)
      return false;
    MultiStreamMemoryPool replacement(gpu, opts);
    if (replacement.stats().device_reserved_bytes != opts.capacity_bytes ||
        free_calls != before + 1)
      return false;
  }
  CompletionQueue queue({gpu, stream, 1});
  Resources resources;
  {
    MultiStreamMemoryPool pool(gpu, opts);
    resources.hold(pool.allocate_shared(256, stream));
  }
  auto done = queue.submit_async(std::move(resources), [] {});
  done.wait();
  before = free_calls;
  fail_sync_at = 1;
  try {
    queue.drain();
    return false;
  } catch (const std::runtime_error&) {
  }
  if (free_calls != before || fail_sync_at) return false;
  MultiStreamMemoryPool recovered(gpu, opts);
  queue.drain();
  return free_calls == before + 1;
}

bool retry_client(Device gpu, runtime::Stream consumer) {
  MemoryPoolOptions opts{MemoryPoolPolicy::Arena, 4096};
  MultiStreamMemoryPool pool(gpu, opts);
  fail_context = true;
  try {
    StreamMemoryPool unknown(gpu);
    return false;
  } catch (const std::runtime_error&) {
    if (fail_context || runtime::fail_lookup) return false;
  }
  for (bool pinned : {false, true}) {
    std::shared_ptr<StreamMemoryPool::PinLease> lease;
    runtime::Stream client{};
    {
      StreamMemoryPool legacy(gpu);
      client = legacy.stream();
      if (pinned) legacy.begin_pin_mode();
      auto* p = legacy.allocate(4096);
      if (cudaMemsetAsync(p, 73, 4096, client) != cudaSuccess) return false;
      legacy.deallocate(p);
      if (pinned) lease = legacy.commit_pin_mode();
      fail_sync = client;
    }
    if (pinned && pool.stats().active_bytes != 4096) return false;
    lease.reset();
    if (fail_sync || pool.stats().active_bytes) return false;
    auto* ptr = pool.allocate(4096, consumer);
    unsigned char value = 0;
    if (cudaMemcpyAsync(&value, ptr, 1, cudaMemcpyDeviceToHost, consumer) ||
        cudaStreamSynchronize(consumer) || value != 73)
      return false;
    pool.release(ptr);
    fail_sync = client;
    try {
      pool.trim();
      return false;
    } catch (const std::runtime_error&) {
      if (fail_sync) return false;
    }
    pool.trim();
    if (pool.stats().ready_bytes != 4096) return false;
  }
#ifdef INFINI_RT_TEST_CUDA_DRIVER
  CUcontext before{}, second{};
  if (cuCtxGetCurrent(&before) || cuCtxCreate(&second, 0, gpu.index()))
    return false;
  opts.device_budget_bytes = 8192;
  fail_growth = true;
  try {
    MultiStreamMemoryPool failed(gpu, opts);
    return false;
  } catch (const std::runtime_error&) {
    auto state = pool.stats();
    if (fail_growth || state.device_budget_bytes ||
        state.device_reserved_bytes != 4096)
      return false;
  }
  opts.device_budget_bytes = 0;
  opts.capacity_bytes = 8192;
  {
    MultiStreamMemoryPool retry(gpu, opts);
  }
  if (cuCtxDestroy(second) || cuCtxSetCurrent(before)) return false;
#endif
  return true;
}

// Run in a fresh process with the OnDemand policy. The SDK can hold
// exactly one segment, so growth requires a real eviction and one retry.
bool bounded_growth(Device gpu, runtime::Stream stream) {
  bounded = true;
  // One segment, one live half and one protected half on another lane.
  // Reuse must succeed in the same call that observes the SDK OOM.
  runtime::Stream other{};
  if (runtime::StreamCreate(&other) != runtime::kSuccess) return false;
  {
    MemoryPoolOptions options{MemoryPoolPolicy::OnDemand};
    options.reuse = StreamReuse::LocalFirst;
    MultiStreamMemoryPool pool(gpu, options);
    auto* base = pool.allocate(8192, stream);
    pool.release(base);
    auto* left = pool.allocate(4096, stream);
    const auto before = allocations;
    auto* right = pool.allocate(4096, other);
    if (allocations != before + 1 || right != left + 4096 ||
        pool.stats().active_bytes != 8192)
      return false;
    pool.release(right);
    pool.release(left);
  }
  if (runtime::StreamDestroy(other) != runtime::kSuccess || held_segment)
    return false;
  constexpr std::size_t initial = 512 << 10, grown = 768 << 10;
  enum class Return { Sync, Async, Storage, Split };
  for (auto path :
       {Return::Sync, Return::Async, Return::Storage, Return::Split}) {
    const int start = allocations, retired = frees;
    void* p = nullptr;
    if (path == Return::Storage) {
      auto storage = Storage::allocate(gpu, initial);
      if (!storage.data()) return false;
    } else {
      if (runtime::Malloc(&p, initial) != runtime::kSuccess) return false;
      if (path == Return::Async) {
        if (runtime::MemsetAsync(p, 17, initial, stream) != runtime::kSuccess ||
            runtime::FreeAsync(p, stream) != runtime::kSuccess)
          return false;
      } else if (runtime::Free(p) != runtime::kSuccess) {
        return false;
      }
    }
    if (allocations != start + 1 || frees != retired) return false;
    if (path == Return::Split) {
      void *left = nullptr, *right = nullptr;
      if (runtime::Malloc(&left, initial / 2) != runtime::kSuccess ||
          runtime::Malloc(&right, initial / 2) != runtime::kSuccess ||
          runtime::Free(left) != runtime::kSuccess ||
          runtime::Malloc(&p, grown) != cudaErrorMemoryAllocation || p ||
          frees != retired || allocations != start + 3 ||
          runtime::Memset(right, 37, initial / 2) != runtime::kSuccess ||
          runtime::Free(right) != runtime::kSuccess)
        return false;
    }
    const int before = allocations;
    if (runtime::Malloc(&p, grown) != runtime::kSuccess || !p ||
        allocations != before + 2 || frees != retired + 1 ||
        runtime::Free(p) != runtime::kSuccess ||
        runtime::ReleaseMemoryPool() != runtime::kSuccess || held_segment ||
        frees != retired + 2)
      return false;
  }
  for (auto error : {cudaErrorMemoryAllocation, cudaErrorUnknown}) {
    forced_error = error;
    void* p = nullptr;
    const int before = allocations;
    if (runtime::Malloc(&p, initial) != error || p ||
        allocations != before + (error == cudaErrorMemoryAllocation ? 2 : 1) ||
        runtime::ReleaseMemoryPool() != runtime::kSuccess)
      return false;
  }
  return true;
}

bool dynamic_legacy(Device gpu) {
  StreamMemoryPool pool(gpu, MemoryPoolPolicy::OnDemand);
  auto* weights = pool.allocate(4 << 20);
  const int start = allocations, released = frees;
  for (int dir : {0, 1, -1}) {
    for (int i = 0; i < 384; ++i) {
      int n = dir == 0 ? 1 : (dir > 0 ? i + 1 : 384 - i);
      auto* p = pool.allocate((1 << 20) + n * 256);
      pool.deallocate(p);
      if (allocations - start != frees - released + 1) return false;
    }
  }
  if (allocations != start + 2) return false;
  fail_growth = true;
  auto* next = pool.allocate(3 << 20);
  pool.deallocate(next);
  auto capacity = pool.retain_allocation(next);
  pool.deallocate(next);
  pool.deallocate(weights);
  return !fail_growth && allocations == start + 4 && capacity == 3 << 20;
}

template <class Pool, class Retire>
bool test_free(Device device, Retire retire, std::size_t bytes) {
  for (auto mode : {Fault::Pending, Fault::Before, Fault::After}) {
    const int calls = free_calls, done = frees;
    std::byte* ptr;
    {
      auto pool = [&] {
        if constexpr (std::is_same_v<Pool, MultiStreamMemoryPool>)
          return Pool(device, {MemoryPoolPolicy::OnDemand});
        else
          return Pool(device, MemoryPoolPolicy::OnDemand);
      }();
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

int main(int argc, char** argv) {
  using namespace infini::rt;
  Device gpu{Device::Type::kNvidia, 0};
  if (int status = test::ProbeDevices(gpu.type())) return status;
  DeviceGuard guard(gpu.type(), 0, true);
  if (argc == 2 && std::string_view(argv[1]) == "--on-demand-grow") {
    if (!runtime::GetExtensionCapabilities().async_allocation) return 77;
    runtime::Stream stream{};
    if (runtime::StreamCreate(&stream) != runtime::kSuccess) return 1;
    const bool passed = bounded_growth(gpu, stream);
    return runtime::StreamDestroy(stream) == runtime::kSuccess && passed ? 0
                                                                         : 1;
  }
  StreamMemoryPool pool(gpu, MemoryPoolPolicy::OnDemand);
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
    MultiStreamMemoryPool multi(gpu, {infini::rt::MemoryPoolPolicy::OnDemand});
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
    if (!test_free<StreamMemoryPool>(
            gpu,
            [exact](auto& p) {
              auto* data = exact ? p.allocate_exact(4096) : p.allocate(4096);
              p.deallocate(data);
              return data;
            },
            4096))
      return 13;
  }
  if (!test_free<MultiStreamMemoryPool>(
          gpu,
          [consumer](auto& p) {
            auto* data = p.allocate(4096, consumer);
            p.release(data);
            return data;
          },
          4096))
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
        for (auto policy :
             {MemoryPoolPolicy::Arena, MemoryPoolPolicy::OnDemand})
          if (!observe_during_handoff(gpu, producer, consumer, target, mode,
                                      query, fail, policy))
            return 17;
  for (auto failure :
       {EventFault::None, EventFault::Create, EventFault::Record})
    for (auto policy : {MemoryPoolPolicy::Arena, MemoryPoolPolicy::OnDemand})
      if (!retire_during_handoff(gpu, producer, target, policy, failure))
        return 19;
  for (auto failure : {DirectFault::Producer, DirectFault::Reader,
                       DirectFault::Device, DirectFault::Free})
    if (!retry_direct(gpu, producer, target, failure)) return 20;
  for (bool drop_pool : {false, true})
    if (!deferred_direct(gpu, producer, drop_pool)) return 21;
  if (!joined_run(gpu, producer, consumer, target)) return 22;
  if (!retry_arena(gpu, consumer)) return 23;
  if (!dynamic_legacy(gpu)) return 24;
  if (!retry_client(gpu, consumer)) return 27;
  // Last test: the SDK consumed the pointer but returned an error.
  // No second submission or replacement is safe for this context.
  const int calls = free_calls;
  const int attempts = allocations;
  {
    MultiStreamMemoryPool last(gpu, {MemoryPoolPolicy::Arena, 4096});
    fault = Fault::After;
  }
  try {
    MultiStreamMemoryPool replacement(gpu, {MemoryPoolPolicy::Arena, 4096});
    return 25;
  } catch (const std::runtime_error&) {
  }
  if (free_calls != calls + 1 || allocations != attempts + 1) return 26;
  if (cudaStreamDestroy(target) != cudaSuccess ||
      cudaStreamDestroy(producer) != cudaSuccess)
    return 18;
  return cudaStreamDestroy(consumer) == cudaSuccess ? 0 : 4;
}
