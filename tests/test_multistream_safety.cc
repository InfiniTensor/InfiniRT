#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/extensions.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/stream_memory_pool.h>

#include <array>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <thread>

#include "device_probe.h"
#include "test_helper.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;

void check(bool ok) {
  if (!ok) throw std::runtime_error("multi-stream pool safety check failed");
}

constexpr auto rejected = test::ExpectThrows<std::logic_error>;

void implicit_arena(Device d, r::Stream stream) {
  // No pool initialization or adapter at either framework entry point.
  void* raw = nullptr;
  std::size_t reserved;
  {
    StreamMemoryPool legacy(d);
    auto* first = legacy.allocate(101);
    check(r::Malloc(&raw, 503) == r::kSuccess && raw != first);
    auto storage = Storage::allocate(d, 700);
    MultiStreamMemoryPool peer(d);
    const auto s = peer.stats();
    reserved = s.device_reserved_bytes;
    check(reserved && reserved >= s.capacity_bytes &&
          reserved - s.capacity_bytes <= peer.alignment_bytes());
#ifdef WITH_CAMBRICON
    const auto granularity =
        r::Runtime<Device::Type::kCambricon>::LinearAllocationGranularity(
            d.index());
    if (granularity && reserved >= granularity &&
        !std::getenv("INFINIRT_ARENA_BYTES"))
      check(reserved % granularity == 0);
#endif
    check(s.requested_bytes == 1304 && s.active_allocations == 3);
    check(r::ReleaseMemoryPool() != r::kSuccess);
    check(r::Free(first) != r::kSuccess);
    legacy.deallocate(first);
    check(peer.stats().active_allocations == 2);
  }
  MultiStreamMemoryPool peer(d);
  check(peer.stats().requested_bytes == 503);
  check(r::Free(raw) == r::kSuccess);
  check(r::Free(raw) != r::kSuccess);
  {
    CompletionQueue queue({d, stream, 1});
    Resources resources;
    resources.hold(Storage::allocate(d, 700));
    check(peer.stats().requested_bytes == 700);
    queue.submit_async(std::move(resources), [] {}).wait();
    check(!peer.stats().active_allocations);
  }
  for (int i = 0; i < 32; ++i) {
    void* p = nullptr;
    check(r::MallocAsync(&p, 503, stream) == r::kSuccess);
    check(r::MemsetAsync(p, i, 503, stream) == r::kSuccess);
    check(r::FreeAsync(p, stream) == r::kSuccess);
  }
  check(r::ReleaseMemoryPool() == r::kSuccess);
  // Concurrent raw clients must converge even when there is no client
  // handle yet. The runtime, not a caller thread, owns the allocation.
  std::array<void*, 4> pointers{};
  std::array<std::thread, 4> workers;
  for (std::size_t i = 0; i < workers.size(); ++i) {
    workers[i] = std::thread([&, i] {
      DeviceGuard guard(d.type(), d.index(), true);
      check(r::Malloc(&pointers[i], 513) == r::kSuccess);
    });
  }
  for (auto& thread : workers) thread.join();
  check(peer.stats().requested_bytes == pointers.size() * 513);
  for (auto p : pointers) check(r::Free(p) == r::kSuccess);
  check(r::ReleaseMemoryPool() == r::kSuccess);
  peer.trim();
  check(!peer.stats().active_allocations &&
        peer.stats().device_reserved_bytes == reserved &&
        peer.stats().largest_free == peer.stats().capacity_bytes);
}

void shared_arena(Device device, r::Stream a, r::Stream b) {
  MemoryPoolOptions o{MemoryPoolPolicy::Arena, 4096};
  o.device_budget_bytes = 5120;
  MultiStreamMemoryPool first(device, o);
  const auto reserved = first.stats().device_reserved_bytes;
  check(reserved >= o.capacity_bytes &&
        reserved - o.capacity_bytes < first.alignment_bytes());
  auto second = std::make_unique<MultiStreamMemoryPool>(device, o);
  auto allocator = second->allocator(a);
  second.reset();
  ExecutionContext ctx{device, a, 1, allocator.get()};
  {
    auto active = ctx.workspace(4095);
    auto view = active.region(32, 256);
    first.record_use(view, b);
    first.acquire(active, a);
    auto imported = Storage::import(
        device, const_cast<void*>(active.data()), 4095,
        std::shared_ptr<void>(nullptr, [](void*) {}), active.kind());
    rejected([&] { first.record_use(imported, b); });
    check(first.stats().requested_bytes == 4095 && !first.stats().free_bytes);
    try {
      first.allocate(1, a);
      check(false);
    } catch (const std::bad_alloc&) {
    }
    check(first.stats().capacity_misses == 1 &&
          first.stats().layout_misses == 0);
    check(first.stats().active_bytes == 4096 &&
          first.stats().device_reserved_bytes == reserved);
    if (a != b) {
      auto foreign = ctx;
      foreign.stream = b;
      rejected([&] { (void)foreign.workspace(256); });
    }
  }
  auto stats = first.stats();
  check(!stats.requested_bytes && stats.free_bytes == 4096 &&
        stats.ready_bytes + stats.pending_bytes == stats.free_bytes);
  auto* data = first.allocate(4096, b);
  first.release(data);
  auto conflict = o;
  conflict.capacity_bytes = 1024;
  rejected([&] { MultiStreamMemoryPool bad(device, conflict); });
  conflict.device_budget_bytes = 0;
  rejected([&] { MultiStreamMemoryPool bad(device, conflict); });
  {
    MultiStreamMemoryPool joined(device);
    StreamMemoryPool legacy(device);
    auto* ptr = legacy.allocate(4096);
    check(joined.stats().active_bytes == 4096);
    legacy.deallocate(ptr);
    legacy.trim();
    check(first.stats().active_bytes == 0 &&
          joined.stats().device_reserved_bytes == reserved);
  }
  check(first.stats().device_reserved_bytes == reserved);
  first.retire_stream(a);
  if (a != b) first.retire_stream(b);
}

void empty_storage(Device device, r::Stream a, r::Stream b) {
  MultiStreamMemoryPool foreign(device, {MemoryPoolPolicy::OnDemand});
  for (auto policy : {MemoryPoolPolicy::Arena, MemoryPoolPolicy::OnDemand,
                      MemoryPoolPolicy::Direct}) {
    MultiStreamMemoryPool pool(device, {policy, 4096});
    auto allocator = pool.allocator(a);
    auto empty = allocator->allocate(device, 0);
    check(empty.valid() && !empty.data() && !empty.capacity() &&
          !empty.retained_bytes() && !pool.stats().active_allocations);
    pool.record_use(empty, b);
    pool.acquire(empty.region(0, 0), a);
    // A genuine empty lease has no stream dependency, even on accelerators.
    pool.acquire(empty, nullptr);
    rejected([&] { foreign.record_use(empty, b); });
    rejected([&] { pool.acquire(Storage::allocate(device, 0), a); });

    auto parent = allocator->allocate(device, 256);
    auto tail = parent.region(256, 0);
    check(tail.id() == parent.id() && tail.retained_bytes() == 256);
    parent = empty;
    pool.record_use(tail, b);
    pool.acquire(tail, a);
    if (a) rejected([&] { pool.acquire(tail, nullptr); });
    pool.trim();
    check(pool.stats().active_allocations == 1);
    tail = empty;
    check(!pool.stats().active_allocations);
  }
}

void trim_segments(Device device, r::Stream a, r::Stream b) {
  MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::OnDemand});
  auto* first = pool.allocate(4096, a);
  pool.release(first);
  auto* left = pool.allocate(1024, a);
  auto* middle = pool.allocate(2048, a);
  auto* right = pool.allocate(1024, a);
  check(first == left && middle == left + 1024 && right == middle + 2048);
  pool.acquire(right, b);
  pool.release(left);
  pool.release(right);
  pool.trim();
  auto s = pool.stats();
  check(s.active_bytes == 2048 && s.ready_bytes == 2048 && !s.pending_bytes &&
        s.fragments == 3);
  // Both tails remain usable around the live middle after trim.
  auto* x = pool.allocate(1024, a);
  auto* y = pool.allocate(1024, a);
  check((x == left && y == right) || (x == right && y == left));
  pool.release(x);
  pool.release(y);
  pool.release(middle);
  pool.trim();
  s = pool.stats();
  check(!s.fragments && !s.free_bytes && !s.active_allocations);
}

void parallel_arenas() {
  constexpr int count = 8;
  std::array<std::thread, count> threads;
  std::array<std::shared_ptr<std::byte>, count> data;
  MemoryPoolOptions o;
  o.device_budget_bytes = count * 256 + 255;  // Includes SDK base padding.
  for (int i = 0; i < count; ++i)
    threads[i] = std::thread([&, i] {
      MultiStreamMemoryPool p(Device{}, o);
      data[i] = p.allocate_shared(256, nullptr);
    });
  for (auto& thread : threads) thread.join();
  MultiStreamMemoryPool p(Device{});
  check(p.stats().active_allocations == count &&
        p.stats().device_reserved_bytes == o.device_budget_bytes);
  for (int i = 0; i < count; ++i)
    for (int j = 0; j < i; ++j) check(data[i] != data[j]);
  data = {};
  check(p.stats().largest_free == count * 256);
}

void cpu_deleter_reentry() {
  CompletionQueue queue({Device{}, nullptr, 1});
  struct Cancel {};
  for (bool cancel : {false, true}) {
    bool blocked = false, cancelled = false;
    Resources batch;
    batch.hold(std::shared_ptr<void>(nullptr, [&](void*) {
      try {
        queue.submit({}, [] {});
      } catch (const std::logic_error&) {
        blocked = true;
      }
    }));
    try {
      queue.submit(std::move(batch), [&] {
        if (cancel) throw Cancel{};
      });
    } catch (const Cancel&) {
      cancelled = true;
    }
    check(blocked && cancelled == cancel);
    queue.drain();
  }
}

#if defined(cudaStreamPerThread) || defined(cudaStreamLegacy)
void default_stream_rejection(Device device) {
  DeviceGuard guard(device.type(), device.index(), true);
  r::Stream stream{};
  check(r::StreamCreate(&stream) == r::kSuccess);
  {
    MultiStreamMemoryPool pool(device,
                               {infini::rt::MemoryPoolPolicy::OnDemand});
    auto* live = pool.allocate(256, stream);
    auto verify = [&](r::Stream special) {
      rejected([&] { CompletionQueue queue({device, special, 1}); });
      rejected([&] { (void)pool.allocate(256, special); });
      rejected([&] { pool.record_use(live, special); });
    };
#ifdef cudaStreamPerThread
    verify(cudaStreamPerThread);
#endif
#ifdef cudaStreamLegacy
    verify(cudaStreamLegacy);
#endif
    pool.release(live);
    pool.trim();
  }
  check(r::StreamDestroy(stream) == r::kSuccess);
}
#endif

void queue_handoff(ExecutionContext ctx) {
  auto q = std::make_unique<CompletionQueue>(ctx);
  bool submitted = false;
  std::weak_ptr<int> owner;
  std::thread worker([&] {
    auto token = std::make_shared<int>(1);
    owner = token;
    Resources batch;
    batch.hold(token);
    q->submit(std::move(batch), [&] {
      submitted = true;
      rejected([&] { q->poll(); });
      std::thread other([&] { rejected([&] { q->drain(); }); });
      other.join();
    });
  });
  worker.join();
  check(submitted);
  q->drain();
  check(owner.expired());
  std::thread cleanup([&] { q.reset(); });
  cleanup.join();
}

#ifdef INFINI_RT_HAS_GRAPH_API
void graph_retirement(ExecutionContext old, ExecutionContext active,
                      bool cancel) {
  std::weak_ptr<void> first, second;
  auto make = [&](std::weak_ptr<void>& token) {
    auto storage = old.workspace(256);
    token = storage.retain();
    Resources resources;
    resources.hold(storage);
    return std::unique_ptr<CapturedGraph>(new CapturedGraph(
        CapturedGraph::capture(old, std::move(resources), [&] {
          check(r::MemsetAsync(const_cast<void*>(storage.data()), 1, 256,
                               old.stream) == r::kSuccess);
        })));
  };
  auto unused = make(first);
  auto launched = make(second);
  launched->launch(old);
  auto dst = active.workspace(256);
  auto* ptr = const_cast<void*>(dst.data());
  Resources resources;
  resources.hold(dst);
  struct Cancel {};
  bool cancelled = false;
  try {
    auto graph = CapturedGraph::capture(active, std::move(resources), [&] {
      unused.reset();
      launched.reset();
      check(!first.expired() && !second.expired());
      check(r::MemsetAsync(ptr, 7, 256, active.stream) == r::kSuccess);
      if (cancel) throw Cancel{};
    });
    check(first.expired() && second.expired());
    graph.launch(active);
    check(r::StreamSynchronize(active.stream) == r::kSuccess);
    unsigned char value = 0;
    check(r::Memcpy(&value, ptr, 1, r::kMemcpyDeviceToHost) == r::kSuccess);
    check(value == 7);
  } catch (const Cancel&) {
    cancelled = true;
  }
  check(cancelled == cancel);
  check(first.expired() && second.expired());
}

void historical_stream(Device device) {
  DeviceGuard guard(device.type(), device.index(), true);
  if (!capabilities(device).graph) return;
  r::Stream a{}, b{};
  check(r::StreamCreate(&a) == r::kSuccess);
  check(r::StreamCreate(&b) == r::kSuccess);
  queue_handoff({device, a, 1});
  graph_retirement({device, a, 1}, {device, b, 2}, false);
  graph_retirement({device, a, 1}, {device, b, 2}, true);
  {
    check(r::ReleaseMemoryPool() == r::kSuccess);
    MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, 512});
    auto scratch = Storage::allocate(device, 256);
    auto* retired = pool.allocate(256, a);
    pool.release(retired);
    check(r::StreamSynchronize(a) == r::kSuccess);
    auto* ptr = const_cast<void*>(scratch.data());
    auto record = [&] {
      check(r::MemsetAsync(ptr, 1, 256, a) == r::kSuccess);
      rejected([&] { pool.trim(); });
      // A miss on B must not record a retirement event on captured A.
      rejected([&] { (void)pool.allocate(256, b); });
    };
    if (r::GetExtensionCapabilities().capture_query) {
      check(r::StreamBeginCapture(
                a, r::StreamCaptureMode::kStreamCaptureModeThreadLocal) ==
            r::kSuccess);
      record();
      auto end = r::StreamEndCaptureChecked(a);
      check(end.status == r::kSuccess && end.graph);
      r::GraphExec exec{};
      check(r::GraphInstantiate(&exec, end.graph) == r::kSuccess);
      check(r::GraphLaunch(exec, a) == r::kSuccess);
      check(r::StreamSynchronize(a) == r::kSuccess);
      check(r::GraphExecDestroy(exec) == r::kSuccess);
      check(r::GraphDestroy(end.graph) == r::kSuccess);
    } else {
      Resources resources;
      resources.hold(scratch);
      auto graph =
          CapturedGraph::capture({device, a, 1}, std::move(resources), record);
      graph.launch({device, a, 1});
    }
    unsigned char value = 0;
    check(r::Memcpy(&value, ptr, 1, r::kMemcpyDeviceToHost) == r::kSuccess);
    check(value == 1);
    pool.trim();
    pool.release(pool.allocate(256, b));
    pool.trim();

    auto* live = pool.allocate(256, b);
    StreamMemoryPool single(device);
    ExecutionContext ctx{device, a, 1};
    CompletionQueue queue(ctx);
    auto work = [&] { check(r::MemsetAsync(ptr, 2, 256, a) == r::kSuccess); };
    Resources owned;
    owned.hold(scratch);
    auto prior = CapturedGraph::capture(ctx, std::move(owned), work);
    Resources inputs;
    inputs.hold(scratch);
    auto graph = CapturedGraph::capture(ctx, std::move(inputs), [&] {
      rejected([&] { pool.record_use(live, a); });
      rejected([&] { pool.release(live); });
      rejected([&] { pool.trim(); });
      rejected([&] { single.trim(); });
      rejected([&] { (void)single.allocate_on_stream(1024, b); });
      rejected([&] { prior.launch(ctx); });
      rejected([&] { CompletionQueue nested(ctx); });
      rejected([&] { queue.submit({}, [] {}); });
      rejected([&] { queue.poll(); });
      rejected([&] { queue.drain(); });
      bool grew = true;
      try {
        (void)single.allocate(1024);
      } catch (const std::exception&) {
        grew = false;
      }
      check(!grew);
      work();
    });
    prior.launch(ctx);
    graph.launch(ctx);
    check(r::StreamSynchronize(a) == r::kSuccess);
    check(r::Memcpy(&value, ptr, 1, r::kMemcpyDeviceToHost) == r::kSuccess);
    check(value == 2);
    pool.release(live);
    pool.trim();
  }
  check(r::ReleaseMemoryPool() == r::kSuccess);
  check(r::StreamDestroy(b) == r::kSuccess);
  check(r::StreamDestroy(a) == r::kSuccess);
}
#endif
}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  check(_putenv_s("INFINIRT_ON_DEMAND_SPLIT_BYTES", "") == 0);
#else
  check(unsetenv("INFINIRT_ON_DEMAND_SPLIT_BYTES") == 0);
#endif
  if (test::RunHostTests(argc, argv)) {
    empty_storage(Device{}, nullptr, nullptr);
    trim_segments(Device{}, nullptr, nullptr);
    parallel_arenas();
    shared_arena(Device{}, nullptr, nullptr);
    cpu_deleter_reentry();
    queue_handoff({Device{}, nullptr, 1});
    MultiStreamMemoryPool pool(Device{},
                               {infini::rt::MemoryPoolPolicy::OnDemand});
    auto* first = pool.allocate(1 << 20, nullptr);
    pool.release(first);
    for (int i = 0; i < 17; ++i) {
      auto* next = pool.allocate(1 << 20, nullptr);
      check(next == first);
      pool.release(next);
    }
    pool.trim();
    return 0;
  }
  Device device(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(device.type())) return status;
  {
    DeviceGuard guard(device.type(), device.index(), true);
    auto caps = r::GetExtensionCapabilities();
    if (caps.current_context || caps.stream_context) {
      r::Stream a{}, b{};
      check(r::StreamCreate(&a) == r::kSuccess);
      check(r::StreamCreate(&b) == r::kSuccess);
      implicit_arena(device, a);
      shared_arena(device, a, b);
      empty_storage(device, a, b);
      trim_segments(device, a, b);
      check(r::StreamDestroy(b) == r::kSuccess);
      check(r::StreamDestroy(a) == r::kSuccess);
    }
  }
#if defined(cudaStreamPerThread) || defined(cudaStreamLegacy)
  default_stream_rejection(device);
#endif
#ifdef INFINI_RT_HAS_GRAPH_API
  historical_stream(device);
#else
  DeviceGuard guard(device.type(), device.index(), true);
  r::Stream stream{};
  check(r::StreamCreate(&stream) == r::kSuccess);
  queue_handoff({device, stream, 1});
  check(r::StreamDestroy(stream) == r::kSuccess);
#endif
}
