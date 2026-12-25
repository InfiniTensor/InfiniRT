#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/stream_memory_pool.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "../src/extension_capabilities.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;

void check(bool ok, const char* expression, int line) {
  if (!ok) {
    std::fprintf(stderr, "line %d: %s failed\n", line, expression);
    std::exit(1);
  }
}
#define CHECK(expr) check((expr), #expr, __LINE__)
#define OK(expr) CHECK((expr) == 0)

using NativePolicy = r::generated_detail::DefaultErrorRuntime;
static_assert(!NativePolicy::kStreamQueryIsFence);
static_assert(NativePolicy::IsUnboundDevice(107002));
static_assert(!NativePolicy::IsUnboundDevice(ACL_SUCCESS));
static_assert(!NativePolicy::IsUnboundDevice(ACL_ERROR_RT_DEVICE_OOM));

aclrtContext current() {
  aclrtContext context = nullptr;
  OK(aclrtGetCurrentContext(&context));
  CHECK(context);
  return context;
}

void check_placement(Device device) {
  const auto granularity =
      r::Runtime<Device::Type::kAscend>::LinearAllocationGranularity(
          device.index());
  const auto page = r::PreferredAllocationGranularity(device);
  StreamMemoryPool client(device);
  MultiStreamMemoryPool arena(device);
  const auto initial = arena.stats();
  if (granularity && initial.device_reserved_bytes >= granularity &&
      !std::getenv("INFINIRT_ARENA_BYTES"))
    CHECK(initial.device_reserved_bytes % granularity == 0);
  // Verify that the charged reservation maps the last usable byte too.
  auto* whole = client.allocate(initial.capacity_bytes);
  unsigned char value = 0x5a, readback = 0;
  auto* end = whole + initial.capacity_bytes - 1;
  OK(r::Memcpy(end, &value, 1, r::kMemcpyHostToDevice));
  OK(r::Memcpy(&readback, end, 1, r::kMemcpyDeviceToHost));
  CHECK(readback == value);
  client.deallocate(whole);
  arena.trim();
  if (!page || (page & (page - 1))) return;
  const auto n = page / 2;
  if (n < arena.alignment_bytes() || page > arena.stats().capacity_bytes / 2)
    return;
  auto* first = client.allocate(n);
  auto* second = client.allocate(n);
  auto* third = client.allocate(n);
  if (reinterpret_cast<std::uintptr_t>(first) % page == 0) {
    CHECK(second == first + page);
    CHECK(third == first + n);
  }
  CHECK(arena.stats().active_bytes == 3 * n);
  for (auto* ptr : {second, first, third}) client.deallocate(ptr);
  arena.trim();
  CHECK(arena.stats().largest_free == arena.stats().capacity_bytes);
}

void exercise_pool(const ExecutionContext& context, aclrtContext other) {
  const auto original = current();
  const auto stream = context.stream;
  r::Stream reader{};
  OK(r::StreamCreate(&reader));
  {
    MultiStreamMemoryPool pool(context.device,
                               {infini::rt::MemoryPoolPolicy::Arena, 8u << 20});
    constexpr std::size_t bytes = 4096;
    auto* live = pool.allocate(bytes, stream);
    auto* idle = pool.allocate(bytes, stream);
    pool.release(idle);
    OK(aclrtSetCurrentContext(other));
    auto reject = [&](auto operation) {
      try {
        operation();
        CHECK(false);
      } catch (const std::invalid_argument&) {
        CHECK(current() == other);
      }
    };
    reject([&] { pool.allocate(bytes, stream); });
    reject([&] { pool.allocate_shared(4 << 20, stream); });
    reject([&] { pool.record_use(live, reader); });
    reject([&] { pool.acquire(live, reader); });
    reject([&] { pool.trim(); });
    OK(aclrtSetCurrentContext(original));
    CHECK(pool.allocate(bytes, stream) == idle);
    pool.record_use(live, reader);
    pool.acquire(live, stream);
    pool.release(live);
    pool.release(idle);
    pool.trim();
    OK(aclrtSetCurrentContext(other));
    reject([&] { pool.trim(); });
    OK(aclrtSetCurrentContext(original));
  }
  OK(r::StreamDestroy(reader));
}

void exercise(const ExecutionContext& context, aclrtContext other) {
  const auto original = current();
  const auto caps = capabilities(context.device);
  CHECK(caps.device_available && current() == original);
  CompletionQueue queue(context);
  CHECK(current() == original);
  constexpr std::size_t bytes = 4096;
  auto buffer = context.workspace(bytes);
  CHECK(current() == original);
  auto* ptr = const_cast<void*>(buffer.data());
  Resources resources;
  resources.hold(buffer);
  int runs = 0;
  OK(aclrtSetCurrentContext(other));
  try {
    queue.submit({}, [&] { ++runs; });
    CHECK(false);
  } catch (const std::invalid_argument&) {
    CHECK(!runs && current() == other);
  }
  OK(aclrtSetCurrentContext(original));
  auto write = [&] {
    CHECK(current() == original);
    OK(r::MemsetAsync(ptr, ++runs, bytes, context.stream));
  };
  auto verify = [&](int expected) {
    queue.drain();
    CHECK(current() == original && runs == expected);
    std::array<unsigned char, bytes> host{};
    OK(r::Memcpy(host.data(), ptr, bytes, r::kMemcpyDeviceToHost));
    for (auto value : host) CHECK(value == expected);
  };
  queue.submit(resources, write);
  verify(1);
  auto done = queue.submit_async(resources, write);
  CHECK(current() == original);
  done.wait();
  verify(2);

  // Neither a switched context nor an exception after enqueue may strand
  // the marker. A retry during drain must never repeat the callback.
  struct Partial {};
  try {
    (void)queue.submit_async(resources, [&] {
      write();
      OK(aclrtSetCurrentContext(other));
      throw Partial{};
    });
    CHECK(false);
  } catch (const Partial&) {
    CHECK(current() == original);
  }
  verify(3);
  queue
      .submit_async(resources,
                    [&] {
                      write();
                      OK(aclrtSetCurrentContext(other));
                    })
      .wait();
  verify(4);

#ifdef INFINI_RT_HAS_GRAPH_API
  if (caps.graph) {
    auto graph = CapturedGraph::capture(context, resources, write);
    CHECK(current() == original);
    auto replay = graph.launch_async(context);
    graph.release_async(queue).wait();
    CHECK(replay.query());
    verify(5);
  }
#endif
  std::printf("Ascend context PASS (%d submissions)\n", runs);
}
}  // namespace

int main() {
  constexpr auto type = Device::Type::kAscend;
  set_runtime_device_type(type);
  int count = 0;
  OK(r::GetDeviceCount(&count));
  if (!count) {
    std::puts("Ascend context skipped (no device)");
    return 77;
  }
  OK(r::SetDevice(0));
  const auto primary = current();
  // A new host thread may not have an ACL context. A guard must bind
  // device zero, and a nested CPU guard must restore that exact context.
  std::thread worker([&] {
    set_runtime_device_type(type);
    int index = -1;
    auto before = r::GetDevice(&index);
    std::printf("ACL initial worker device status %d\n", int(before));
    DeviceGuard first(type, 0, true);
    OK(r::GetDevice(&index));
    CHECK(index == 0);
    auto bound = current();
#ifdef WITH_CPU
    {
      DeviceGuard cpu(Device::Type::kCpu, 0, true);
    }
#endif
    CHECK(runtime_device_type() == type && current() == bound);
  });
  worker.join();
  CHECK(current() == primary);
  check_placement(Device(type, 0));
  aclrtContext custom = nullptr;
  OK(aclrtCreateContext(&custom, 0));
  CHECK(custom && custom != primary);
  for (auto target : {primary, custom}) {
    OK(aclrtSetCurrentContext(target));
    ExecutionContext context{Device(type, 0), nullptr, 1};
    OK(r::StreamCreate(&context.stream));
    exercise_pool(context, target == primary ? custom : primary);
    exercise(context, target == primary ? custom : primary);
    CHECK(current() == target);
    OK(r::ReleaseMemoryPool());
    OK(r::StreamDestroy(context.stream));
  }
  OK(aclrtSetCurrentContext(primary));
  OK(aclrtDestroyContext(custom));
}
