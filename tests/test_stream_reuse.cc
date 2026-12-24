#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/stream_memory_pool.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <map>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "device_probe.h"

#ifdef INFINI_RT_TEST_CPU_FAULTS
#include "../src/extension_capabilities.h"

namespace {
thread_local long outstanding = 0;
thread_local bool deny_growth = false;
// Simulate an SDK that sometimes returns a misaligned segment.
alignas(256) thread_local std::byte segment[512];
thread_local std::byte* native = nullptr;
thread_local std::size_t last_bytes = 0, allocations = 0;
}  // namespace

void* operator new(std::size_t size) {
  if (auto* ptr = std::malloc(size ? size : 1)) {
    ++outstanding;
    return ptr;
  }
  throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept {
  if (ptr) --outstanding;
  std::free(ptr);
}
void operator delete(void* ptr, std::size_t) noexcept {
  ::operator delete(ptr);
}

namespace infini::rt::runtime {
static_assert(generated_detail::kDefaultDeviceType == Device::Type::kCpu);
Error NativeMalloc(void** ptr, std::size_t size) {
  using Backend = generated_detail::DefaultErrorRuntime;
  if (native) {
    if (last_bytes || size > sizeof(segment) - 1) std::abort();
    ++allocations;
    last_bytes = size;
    *ptr = native;
    return kSuccess;
  }
  if (!deny_growth) return Backend::Malloc(ptr, size);
  *ptr = nullptr;
  return Backend::kErrorMemoryAllocation;
}

Error NativeFree(void* ptr) {
  if (!native) return generated_detail::DefaultErrorRuntime::Free(ptr);
  if (ptr != native || !last_bytes) std::abort();
  last_bytes = 0;
  return kSuccess;
}

thread_local bool probe_context = false;
thread_local long long probe_status = 0;
ExtensionCapabilities GetExtensionCapabilities() {
  Error status;
  auto caps = QueryExtensionCapabilities(&status);
  caps.stream_context = probe_context;
  return caps;
}
GraphContext PoolContext(Stream stream) {
  auto result = CurrentGraphContext(stream);
  if (std::exchange(probe_context, false)) {
    result.native_status = probe_status;
    if (!probe_status) result.scope = GraphContext::Scope::Unknown;
  }
  return result;
}
}  // namespace infini::rt::runtime
#endif

#ifdef __linux__
// Make the dependency path deterministic even when the device finishes a
// small copy before the host's next call. All events and waits remain real.
namespace infini::rt::runtime {
namespace {
using Backend = generated_detail::DefaultErrorRuntime;
#ifdef WITH_ASCEND
enum class Fault { None, Create, Record, Wait, Destroy };
#endif
struct Trace {
  bool busy = false;
#ifdef WITH_ASCEND
  Fault fault = Fault::None;
  int creates = 0, destroys = 0, queries = 0;
  bool fail(Fault point) {
    if (fault != point) return false;
    fault = Fault::None;
    return true;
  }
#endif
  std::map<Event, Stream> sources;
  std::vector<std::pair<Stream, Stream>> edges;
};
thread_local Trace trace;
thread_local std::function<void()> on_wait;
}  // namespace

#ifdef WITH_ASCEND
Error EventCreateWithFlags(Event* event, unsigned flags) {
  if (flags == ACL_EVENT_SYNC) {
    ++trace.creates;
    if (trace.fail(Fault::Create)) return static_cast<Error>(1);
  }
  return Backend::EventCreateWithFlags(reinterpret_cast<Backend::Event*>(event),
                                       flags);
}
Error EventDestroy(Event event) {
  ++trace.destroys;
  auto status = Backend::EventDestroy(static_cast<Backend::Event>(event));
  return trace.fail(Fault::Destroy) ? static_cast<Error>(1) : status;
}
#endif

Error EventSynchronize(Event event) {
  if (on_wait) std::exchange(on_wait, {})();
  return Backend::EventSynchronize(static_cast<Backend::Event>(event));
}

#ifdef WITH_NVIDIA
thread_local bool inject_oom = false;
Error NativeMallocAsync(void** ptr, std::size_t size, Stream stream) {
  if (std::exchange(inject_oom, false)) {
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  return cudaMallocAsync(ptr, size, stream);
}
#endif

#if defined(WITH_NVIDIA) || defined(WITH_HYGON) || defined(WITH_METAX) || \
    defined(WITH_ASCEND) || defined(WITH_CAMBRICON)
Error StreamQuery(Stream stream) {
#ifdef WITH_ASCEND
  ++trace.queries;
#endif
  if (trace.busy) return Backend::kEventNotReady;
#ifdef WITH_NVIDIA
  return cudaStreamQuery(stream);
#else
  return Backend::StreamQuery(stream);
#endif
}
#endif

Error EventRecord(Event event, Stream stream) {
#ifdef WITH_ASCEND
  if (trace.fail(Fault::Record)) return static_cast<Error>(1);
#endif
  trace.sources[event] = stream;
  return Backend::EventRecord(static_cast<Backend::Event>(event), stream);
}
Error StreamWaitEvent(Stream stream, Event event, unsigned flags) {
#ifdef WITH_ASCEND
  if (trace.fail(Fault::Wait)) return static_cast<Error>(1);
#endif
  trace.edges.emplace_back(trace.sources.at(event), stream);
  return Backend::StreamWaitEvent(stream, static_cast<Backend::Event>(event),
                                  flags);
}
}  // namespace infini::rt::runtime
#endif

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
constexpr size_t bytes = 4096;

void check(bool valid, const char* message) {
  if (!valid) throw std::runtime_error(message);
}
void ok(r::Error status) {
  if (status != r::kSuccess)
    throw std::runtime_error("runtime error " + std::to_string(status));
}
template <class F>
void rejected(F operation) {
  try {
    operation();
  } catch (const std::logic_error&) {
    return;
  }
  throw std::runtime_error("unsafe pool operation accepted");
}

void verify(const void* data, int value) {
  std::vector<unsigned char> result(bytes);
  ok(r::Memcpy(result.data(), data, bytes, r::kMemcpyDeviceToHost));
  check(std::all_of(result.begin(), result.end(),
                    [value](auto x) { return x == value; }),
        "incorrect contents after stream handoff");
}

void ownership(Device device, r::Stream stream) {
  MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, bytes * 2});
  auto first = pool.allocate_shared(bytes, stream);
  auto* ptr = first.get();
  rejected([&] { pool.release(ptr); });
  auto last = first;
  first.reset();
  pool.trim();
  auto* other = pool.allocate(bytes, stream);
  check(other != ptr, "live shared block recycled");
  if (stream) ok(r::MemsetAsync(ptr, 31, bytes, stream));
  std::async(std::launch::async, [&, owner = std::move(last)]() mutable {
    DeviceGuard guard(device.type(), device.index(), true);
#ifdef __linux__
    r::trace.busy = true;
#endif
    owner.reset();
    auto* next = pool.allocate(bytes, stream);
    check(next == ptr, "same-stream handoff missed the retired block");
    pool.record_use(next, stream);
    pool.acquire(next, stream);
    pool.release(next);
#ifdef __linux__
    check(r::trace.sources.empty(), "same-stream handoff recorded an event");
#endif
    rejected([&] { pool.acquire(next, stream); });
    rejected([&] { pool.record_use(next, stream); });
    rejected([&] { pool.release(next); });
  }).get();
  pool.release(other);
  pool.trim();
}

void owner_outlives_pool(Device device, r::Stream stream) {
  std::shared_ptr<std::byte> owner;
  {
    MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, bytes * 2});
    owner = pool.allocate_shared(bytes, stream);
    if (stream)
      ok(r::MemsetAsync(owner.get(), 79, bytes, stream));
    else
      ok(r::Memset(owner.get(), 79, bytes));
  }
  if (stream) ok(r::StreamSynchronize(stream));
  DeviceGuard guard(device.type(), device.index(), true);
  verify(owner.get(), 79);
  std::async(std::launch::async, [last = std::move(owner)]() mutable {
    last.reset();
  }).get();
}

void concurrent(Device device, r::Stream a, r::Stream b) {
  MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, bytes * 2});
  auto work = [&](r::Stream stream, int base) {
    DeviceGuard guard(device.type(), device.index(), true);
    for (int i = 0; i < 32; ++i) {
      auto ptr = pool.allocate_shared(bytes, stream);
      if (stream) {
        ok(r::MemsetAsync(ptr.get(), base + i, bytes, stream));
        ok(r::StreamSynchronize(stream));
      } else {
        ok(r::Memset(ptr.get(), base + i, bytes));
      }
      verify(ptr.get(), base + i);
    }
  };
  auto worker = std::async(std::launch::async, work, a, 1);
  work(b, 128);
  worker.get();
  pool.trim();
}

#ifdef INFINI_RT_TEST_CPU_FAULTS
void native_alignment() {
  infini::rt::StreamMemoryPool pool(Device{});
  auto verify = [&](std::byte* raw, std::size_t count, std::size_t bytes) {
    native = raw;
    auto* ptr = pool.allocate(256);
    check(ptr == (raw == segment ? segment : segment + 256),
          "wrong slice start");
    check(last_bytes == bytes && allocations == count, "wrong SDK request");
    std::memset(ptr, 7, 256);
    pool.deallocate(ptr);
    pool.trim();
    check(!last_bytes, "native segment still retained");
    native = nullptr;
  };
  verify(segment, 1, 256);
  verify(segment + 1, 3, 511);
  verify(segment + 1, 4, 511);
}

void failed_growth() {
  MultiStreamMemoryPool pool(Device{},
                             {infini::rt::MemoryPoolPolicy::OnDemand});
  auto* live = pool.allocate(1, nullptr);
  deny_growth = true;
  auto fail = [&](std::size_t i) {
    try {
      pool.allocate((256u << 20) + i * 256, nullptr);
    } catch (const std::runtime_error&) {
      return;
    }
    throw std::runtime_error("injected allocation failure ignored");
  };
  fail(1);
  pool.trim();
  const auto baseline = outstanding;
  for (std::size_t i = 2; i <= 257; ++i) fail(i);
  deny_growth = false;
  check(outstanding == baseline, "failed growth retained empty bins");
  pool.trim();
  check(outstanding == baseline, "trim retained empty bins");
  pool.release(live);
}

void invalid_context() {
  for (auto status : {0, 801}) {
    r::probe_context = true;
    r::probe_status = status;
    try {
      MultiStreamMemoryPool pool(Device{},
                                 {infini::rt::MemoryPoolPolicy::OnDemand});
    } catch (const std::runtime_error& error) {
      check(!r::probe_context &&
                std::string(error.what()).find(std::to_string(status)) !=
                    std::string::npos,
            "pool lost its context probe status");
      continue;
    }
    throw std::runtime_error("pool accepted an invalid stream identity");
  }
}
#endif

#ifdef __linux__
// A real checkpoint wait may depend on another thread dropping an unrelated
// alias. Trigger that release exactly at the wait, with a bounded watchdog.
void release_during_drain(Device device, r::Stream a, r::Stream b,
                          bool pressure) {
  MultiStreamMemoryPool pool(device, {infini::rt::MemoryPoolPolicy::OnDemand});
  auto owner = pool.allocate_shared(bytes, a);
  pool.release(pool.allocate(bytes, b));
  std::future<void> worker;
  bool released = false;
  r::on_wait = [&] {
    worker = std::async(std::launch::async, [&] { owner.reset(); });
    released =
        worker.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
  };
  std::shared_ptr<std::byte> grown;
  if (pressure) {
#ifdef WITH_NVIDIA
    r::inject_oom = true;
    grown = pool.allocate_shared(1 << 20, b);
    check(!r::inject_oom, "allocation did not reach the OOM path");
#endif
  } else {
    pool.trim();
  }
  if (worker.valid()) worker.get();
  check(released, "pool blocked an independent release while waiting");
  r::trace.sources.clear();
  pool.trim();
  check(r::trace.sources.size() == 1 && r::trace.sources.begin()->second == a,
        "concurrent release was not sealed by a fresh event");
}

void expect_waits(
    std::initializer_list<std::pair<r::Stream, r::Stream>> edges) {
  check(std::is_permutation(edges.begin(), edges.end(), r::trace.edges.begin(),
                            r::trace.edges.end()),
        "missing or redundant cross-stream dependency");
  r::trace.edges.clear();
}
#endif

void lane_lifetime(Device device, r::Stream a, r::Stream b, r::Stream c) {
  MultiStreamMemoryPool pool(device, {infini::rt::MemoryPoolPolicy::OnDemand});
  auto* first = pool.allocate(bytes, a);
  auto* other = pool.allocate(bytes, b);
  pool.release(first);
  pool.trim();
  // An empty inline slot must not shadow an existing secondary lane.
  auto* second = pool.allocate(bytes, b);
  auto* third = pool.allocate(bytes, c);
  pool.release(second);
  pool.release(other);
  check(pool.allocate(bytes, b) == other, "split same-stream free list");
  pool.acquire(third, b);
  pool.release(third);
  check(pool.allocate(bytes, b) == third, "lost migrated block");
  pool.acquire(other, a);
  pool.release(other);
  pool.release(third);
  pool.trim();
}

void dependencies(Device device, r::Stream a, r::Stream b, r::Stream c) {
#ifndef WITH_ASCEND
  // The three Storage objects now consume five slices of this same Arena.
  MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, bytes * 6});
#endif
  auto left = Storage::allocate(device, bytes);
  auto right = Storage::allocate(device, bytes);
  // Kunlun emulates MemsetAsync with a synchronous default-stream copy.
  // Stage the patterns first so all writes being ordered use real streams.
  auto patterns = Storage::allocate(device, 3 * bytes);
  auto* source = static_cast<std::byte*>(const_cast<void*>(patterns.data()));
  ok(r::Memset(source, 17, bytes));
  ok(r::Memset(source + bytes, 23, bytes));
  ok(r::Memset(source + 2 * bytes, 41, bytes));
#ifdef WITH_ASCEND
  MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::OnDemand});
#endif
  auto* ptr = pool.allocate(bytes, a);
#ifdef WITH_ASCEND
  auto* local = pool.allocate(bytes, a);
  pool.release(local);
#endif
#ifdef __linux__
  r::trace = {};
  r::trace.busy = true;
#endif
  ok(r::MemcpyAsync(ptr, source, bytes, r::kMemcpyDeviceToDevice, a));
  pool.record_use(ptr, b);
  pool.record_use(ptr, b);
  ok(r::MemcpyAsync(const_cast<void*>(left.data()), ptr, bytes,
                    r::kMemcpyDeviceToDevice, b));
  pool.record_use(ptr, c);
  ok(r::MemcpyAsync(const_cast<void*>(right.data()), ptr, bytes,
                    r::kMemcpyDeviceToDevice, c));
#ifdef __linux__
  expect_waits({{a, b}, {a, c}});
#endif
  pool.acquire(ptr, a);
#ifdef __linux__
  expect_waits({{b, a}, {c, a}});
#endif
  ok(r::MemcpyAsync(ptr, source + bytes, bytes, r::kMemcpyDeviceToDevice, a));
  pool.release(ptr);
  auto* next = pool.allocate(bytes, b);
  check(next == ptr, "busy block not handed off");
  ok(r::MemcpyAsync(next, source + 2 * bytes, bytes, r::kMemcpyDeviceToDevice,
                    b));
  pool.acquire(next, c);
  pool.record_use(next, b);
#ifdef __linux__
  expect_waits({{a, b}, {b, c}, {c, b}});
#endif
  pool.release(next);
  // Even on the primary stream, reusing the block must join the reader.
  auto* joined = pool.allocate(bytes, c);
  check(joined == next, "multi-reader block not reused");
#ifdef __linux__
  expect_waits({{b, c}});
  r::trace = {};
#endif
  ok(r::StreamSynchronize(c));
  verify(left.data(), 17);
  verify(right.data(), 17);
  verify(joined, 41);
  pool.release(joined);
  auto* ready = pool.allocate(bytes, b);
#ifdef WITH_ASCEND
  check(ready != joined && ready != local, "local reserve migrated");
  pool.release(ready);
  for (int round = 0; round < 16; ++round) {
    for (auto stream : {a, b, c}) {
      auto* p = pool.allocate(bytes, stream);
      check(p == (stream == a   ? local
                  : stream == b ? ready
                                : joined),
            "lost local reserve");
      pool.release(p);
    }
  }
#ifdef __linux__
  check(r::trace.sources.empty(), "local reuse recorded an event");
#endif
#else
  check(ready == joined, "ready block not reused");
#ifdef __linux__
  if (r::GetExtensionCapabilities().stream_query)
    check(r::trace.sources.empty(), "ready handoff recorded an event");
#endif
  pool.release(ready);
#endif
  pool.trim();
}

#ifdef WITH_ASCEND
// A short burst of writes can still be in flight after aclrtStreamQuery
// reports COMPLETE. Check actual data as well as the dependency trace.
void pending_writes(Device device, r::Stream producer, r::Stream consumer) {
  MultiStreamMemoryPool pool(device, {infini::rt::MemoryPoolPolicy::OnDemand});
  constexpr int rounds = 128;
  auto dst = Storage::allocate(device, bytes * rounds);
  auto* snapshots = static_cast<std::byte*>(const_cast<void*>(dst.data()));
  auto* local = pool.allocate(bytes, producer);
  auto* transfer = pool.allocate(bytes, producer);
  pool.release(local);
  pool.release(transfer);
#ifdef __linux__
  r::trace = {};
#endif
  for (int round = 0; round < rounds; ++round) {
    auto* p = pool.allocate(bytes, producer);
    for (int i = 0; i < 32; ++i)
      ok(r::MemsetAsync(p, round + i, bytes, producer));
    pool.release(p);
    auto* next = pool.allocate(bytes, consumer);
    check(next == p, "cross-stream block not reused");
    ok(r::MemcpyAsync(snapshots + round * bytes, next, bytes,
                      r::kMemcpyDeviceToDevice, consumer));
    pool.acquire(next, producer);
    pool.release(next);
  }
  // All generations were submitted before any host synchronization.
  ok(r::StreamSynchronize(producer));
  for (int round = 0; round < rounds; ++round)
    verify(snapshots + round * bytes, round + 31);
#ifdef __linux__
  check(r::trace.queries == 0 && r::trace.edges.size() == 2 * rounds &&
            r::trace.creates == 8 && r::trace.destroys == 0,
        "expected bounded event reuse and a fresh wait per transfer");
#endif
  pool.trim();
}

#ifdef __linux__
void dependency_retry(Device device, r::Stream a, r::Stream b) {
  using r::Fault;
  for (auto fault :
       {Fault::Create, Fault::Record, Fault::Wait, Fault::Destroy}) {
    MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, bytes});
    auto* ptr = pool.allocate(bytes, a);
    r::trace = {};
    if (fault != Fault::Create)
      for (int i = 0; i < 8; ++i) pool.acquire(ptr, i % 2 ? a : b);
    ok(r::MemsetAsync(ptr, 81, bytes, a));
    pool.release(ptr);
    r::trace.fault = fault;
    bool failed = false;
    try {
      if (fault == Fault::Destroy)
        pool.trim();
      else
        (void)pool.allocate(bytes, b);
    } catch (const std::runtime_error&) {
      failed = true;
    }
    int discarded = fault == Fault::Destroy ? 8 : fault != Fault::Create;
    check(failed && r::trace.fault == Fault::None &&
              r::trace.destroys == discarded,
          "unexpected dependency cleanup after a failed operation");
    r::trace = {};
    auto* retry = pool.allocate(bytes, b);
    check(retry == ptr, "retry lost the block");
    expect_waits({{a, b}});
    ok(r::StreamSynchronize(b));
    verify(retry, 81);
    for (int i = 0; i < 8; ++i) pool.acquire(retry, i % 2 ? b : a);
    check(r::trace.creates == (fault == Fault::Create ? 8 : discarded),
          "retry lost or reused an invalid dependency event");
    pool.release(retry);
    pool.trim();
  }
}
#endif
#endif

#ifdef INFINI_RT_HAS_GRAPH_API
void graph_owner(Device device, r::Stream stream, r::Stream other) {
  if (!capabilities(device).graph) return;
  MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, bytes * 2});
  auto owner = pool.allocate_shared(bytes, stream);
  auto* ptr = owner.get();
  std::weak_ptr<std::byte> weak = owner;
  Resources resources;
  resources.hold(std::move(owner));
  ExecutionContext ctx{device, stream, 1};
  std::byte* scratch;
  {
    auto graph = CapturedGraph::capture(ctx, std::move(resources), [&] {
      rejected([&] { pool.acquire(ptr, other); });
      rejected([&] { pool.record_use(ptr, other); });
      rejected([&] { (void)pool.allocate_shared(bytes, stream); });
      ok(r::MemsetAsync(ptr, 53, bytes, stream));
    });
    scratch = pool.allocate(bytes, stream);
    check(!weak.expired() && scratch != ptr, "graph lost its pooled block");
    graph.launch(ctx);
    ok(r::StreamSynchronize(stream));
    verify(ptr, 53);
    graph.launch(ctx);
  }
  check(weak.expired(), "graph retained the owner after destruction");
  auto* reused = pool.allocate(bytes, stream);
  check(reused == ptr, "graph block not returned to the pool");
  pool.release(reused);
  pool.release(scratch);
  pool.trim();
}
#endif
}  // namespace

int main(int argc, char** argv) {
  if (test::RunHostTests(argc, argv)) {
    DeviceGuard guard(Device::Type::kCpu, 0, true);
#ifdef INFINI_RT_TEST_CPU_FAULTS
    invalid_context();
    native_alignment();
    failed_growth();
#endif
    ownership(Device{}, nullptr);
    owner_outlives_pool(Device{}, nullptr);
    concurrent(Device{}, nullptr, nullptr);
    return 0;
  }
  Device device(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(device.type())) return status;
  DeviceGuard guard(device.type(), device.index(), true);
  r::Stream a{}, b{}, c{};
  ok(r::StreamCreate(&a));
  ok(r::StreamCreate(&b));
  ok(r::StreamCreate(&c));
  ownership(device, a);
  owner_outlives_pool(device, a);
  concurrent(device, a, b);
#ifdef __linux__
  release_during_drain(device, a, b, false);
#ifdef WITH_NVIDIA
  if (r::GetExtensionCapabilities().async_allocation)
    release_during_drain(device, a, b, true);
#endif
#endif
  lane_lifetime(device, a, b, c);
  dependencies(device, a, b, c);
  ok(r::ReleaseMemoryPool());
#ifdef WITH_ASCEND
  pending_writes(device, a, b);
  ok(r::ReleaseMemoryPool());
#ifdef __linux__
  dependency_retry(device, a, b);
#endif
#endif
#ifdef INFINI_RT_HAS_GRAPH_API
  graph_owner(device, a, b);
#endif
  ok(r::StreamDestroy(c));
  ok(r::StreamDestroy(b));
  ok(r::StreamDestroy(a));
}
