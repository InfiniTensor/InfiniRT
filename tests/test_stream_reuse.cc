#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>

#include <algorithm>
#include <future>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__) && defined(INFINI_RT_HAS_GRAPH_API)
// Make the dependency path deterministic even when the device finishes a
// small copy before the host's next call. All events and waits remain real.
namespace infini::rt::runtime {
namespace {
using Backend = generated_detail::DefaultErrorRuntime;
struct Trace {
  bool busy = false;
  std::map<Event, Stream> sources;
  std::vector<std::pair<Stream, Stream>> edges;
};
thread_local Trace trace;
}  // namespace

#if defined(WITH_NVIDIA) || defined(WITH_HYGON) || defined(WITH_METAX) || \
    defined(WITH_ASCEND) || defined(WITH_CAMBRICON)
Error StreamQuery(Stream stream) {
  if (trace.busy) return Backend::kEventNotReady;
#ifdef WITH_NVIDIA
  return cudaStreamQuery(stream);
#else
  return Backend::StreamQuery(stream);
#endif
}
#endif

Error EventRecord(Event event, Stream stream) {
  trace.sources[event] = stream;
  return Backend::EventRecord(static_cast<Backend::Event>(event), stream);
}
Error StreamWaitEvent(Stream stream, Event event, unsigned flags) {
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
  MultiStreamMemoryPool pool(device);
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
#if defined(__linux__) && defined(INFINI_RT_HAS_GRAPH_API)
    r::trace.busy = true;
#endif
    owner.reset();
    auto* next = pool.allocate(bytes, stream);
    check(next == ptr, "same-stream handoff missed the retired block");
    pool.record_use(next, stream);
    pool.acquire(next, stream);
    pool.release(next);
#if defined(__linux__) && defined(INFINI_RT_HAS_GRAPH_API)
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
    MultiStreamMemoryPool pool(device);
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
  MultiStreamMemoryPool pool(device);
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

#ifdef INFINI_RT_HAS_GRAPH_API
#ifdef __linux__
void expect_waits(
    std::initializer_list<std::pair<r::Stream, r::Stream>> edges) {
  check(std::is_permutation(edges.begin(), edges.end(), r::trace.edges.begin(),
                            r::trace.edges.end()),
        "missing or redundant cross-stream dependency");
  r::trace.edges.clear();
}
#endif

void dependencies(Device device, r::Stream a, r::Stream b, r::Stream c) {
  auto left = Storage::allocate(device, bytes);
  auto right = Storage::allocate(device, bytes);
  MultiStreamMemoryPool pool(device);
  auto* ptr = pool.allocate(bytes, a);
#ifdef WITH_ASCEND
  auto* local = pool.allocate(bytes, a);
  pool.release(local);
#endif
#ifdef __linux__
  r::trace = {};
  r::trace.busy = true;
#endif
  ok(r::MemsetAsync(ptr, 17, bytes, a));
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
  ok(r::MemsetAsync(ptr, 23, bytes, a));
  pool.release(ptr);
  auto* next = pool.allocate(bytes, b);
  check(next == ptr, "busy block not handed off");
  ok(r::MemsetAsync(next, 41, bytes, b));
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
  MultiStreamMemoryPool pool(device);
  auto dst = Storage::allocate(device, bytes);
  auto* local = pool.allocate(bytes, producer);
  auto* transfer = pool.allocate(bytes, producer);
  pool.release(local);
  pool.release(transfer);
  for (int round = 0; round < 128; ++round) {
    auto* p = pool.allocate(bytes, producer);
    for (int i = 0; i < 32; ++i)
      ok(r::MemsetAsync(p, round + i, bytes, producer));
    pool.release(p);
    auto* next = pool.allocate(bytes, consumer);
    check(next == p, "cross-stream block not reused");
    ok(r::MemcpyAsync(const_cast<void*>(dst.data()), next, bytes,
                      r::kMemcpyDeviceToDevice, consumer));
    ok(r::StreamSynchronize(consumer));
    verify(dst.data(), round + 31);
    pool.acquire(next, producer);
    pool.release(next);
  }
  pool.trim();
}
#endif

void graph_owner(Device device, r::Stream stream, r::Stream other) {
  if (!capabilities(device).graph) return;
  MultiStreamMemoryPool pool(device);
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

int main() {
  if (DeviceEnabled<Device::Type::kCpu>::value) {
    DeviceGuard guard(Device::Type::kCpu, 0, true);
    ownership(Device{}, nullptr);
    owner_outlives_pool(Device{}, nullptr);
    concurrent(Device{}, nullptr, nullptr);
  }
#ifdef INFINI_RT_HAS_GRAPH_API
  Device device(r::generated_detail::kDefaultDeviceType);
  DeviceGuard guard(device.type(), device.index(), true);
  r::Stream a{}, b{}, c{};
  ok(r::StreamCreate(&a));
  ok(r::StreamCreate(&b));
  ok(r::StreamCreate(&c));
  ownership(device, a);
  owner_outlives_pool(device, a);
  concurrent(device, a, b);
  dependencies(device, a, b, c);
#ifdef WITH_ASCEND
  pending_writes(device, a, b);
#endif
  graph_owner(device, a, b);
  ok(r::StreamDestroy(c));
  ok(r::StreamDestroy(b));
  ok(r::StreamDestroy(a));
#endif
}
