#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "device_probe.h"

using namespace infini::rt;
namespace r = infini::rt::runtime;
namespace {
#define check(ok)                             \
  do {                                        \
    if (!(ok)) throw std::runtime_error(#ok); \
  } while (false)

void fragmentation() {
  constexpr std::size_t capacity = 2 << 20;
  MultiStreamMemoryPool pool({}, {MemoryPoolPolicy::Arena, capacity});
  std::mt19937 rng(42);
  struct Span {
    std::shared_ptr<std::byte> ptr;
    std::size_t bytes;
    unsigned char value;
    void verify() {
      auto* data = reinterpret_cast<unsigned char*>(ptr.get());
      check(
          std::all_of(data, data + bytes, [&](auto v) { return value == v; }));
    }
  };
  std::vector<Span> live;
  std::size_t active = 0;
  for (int i = 0; i < 16000; ++i) {
    auto stats = pool.stats();
    check(stats.active_bytes == active &&
          stats.active_allocations == live.size());
    std::size_t bytes = 1 + rng() % 8192;
    if (live.empty() || (rng() % 8 < 5 && stats.largest_free >= bytes)) {
      auto ptr =
          pool.allocate_shared(bytes, nullptr,
                               rng() % 4 ? AllocationLifetime::Temporary
                                         : AllocationLifetime::Persistent);
      unsigned char value = rng();
      std::memset(ptr.get(), value, bytes);
      live.push_back({ptr, bytes, value});
      active += (bytes + 255) / 256 * 256;
    } else {
      std::swap(live.back(), live[rng() % live.size()]);
      live.back().verify();
      active -= (live.back().bytes + 255) / 256 * 256;
      live.pop_back();
    }
  }
  for (auto& span : live) span.verify();
  live.clear();
  check(pool.stats().fragments == 1 && pool.stats().largest_free == capacity);
}

void contiguous(Device device, r::Stream a, r::Stream b) {
  {
    MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, 2048});
    auto* first = pool.allocate(768, a);
    auto* live = pool.allocate(256, a);
    auto* third = pool.allocate(512, a);
    auto* last = pool.allocate(512, a);
    pool.release(first);
    pool.release(third);
    pool.trim();
    pool.release(last);
    check(pool.stats().largest_free == 1024);
    auto* combined = pool.allocate(1024, a);
    check(combined == third);
    pool.release(combined);
    pool.release(live);
  }
  for (auto lifetime :
       {AllocationLifetime::Temporary, AllocationLifetime::Persistent}) {
    MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, 2048});
    auto* first = pool.allocate(512, a);
    auto* second = pool.allocate(512, b);
    auto* third = pool.allocate(512, a);
    auto* fourth = pool.allocate(512, b);
    pool.record_use(second, a);
    pool.record_use(third, b);
    for (auto* block : {first, second, third, fourth}) pool.release(block);
    check(pool.stats().largest_free == 2048);
    // Pop an interior fragment and reconnect the two resulting runs.
    auto* middle = pool.allocate(512, a);
    if (a != b) check(middle == third && pool.stats().largest_free == 1024);
    pool.release(middle);
    auto large = pool.allocate_shared(1792, a, lifetime);
    const bool high = lifetime == AllocationLifetime::Persistent;
    check(large.get() == first + (high ? 256 : 0));
    auto* remainder = pool.allocate(256, b);
    check(remainder == first + (high ? 0 : 1792));
    pool.release(remainder);
  }
}

void local_first(Device device, r::Stream a, r::Stream b, r::Stream c) {
  MemoryPoolOptions opts{MemoryPoolPolicy::OnDemand};
  opts.reuse = StreamReuse::LocalFirst;
  {
    MultiStreamMemoryPool pool(device, opts);
    auto* only = pool.allocate(4096, a);
    auto* live = pool.allocate(8192, a);
    pool.release(only);
    auto* other = pool.allocate(4096, b);
    check(other != only);
    pool.release(live);
    auto* another = pool.allocate(4096, c);
    check(another != only);
    pool.release(another);
    pool.release(other);
  }
  {
    MultiStreamMemoryPool pool(device, opts);
    auto* first = pool.allocate(4096, a);
    auto* spare = pool.allocate(4096, a);
    auto* only = pool.allocate(4096, b);
    for (auto* block : {first, spare, only}) pool.release(block);
    auto* moved = pool.allocate(4096, c);
    check((moved == first || moved == spare) && pool.stats().fragments == 3);
    auto* local = pool.allocate(4096, b);
    check(local == only);
    pool.release(local);
    pool.release(moved);
  }
}

void exercise(Device device, r::Stream a, r::Stream b) {
  contiguous(device, a, b);
  constexpr std::size_t cap = 1 << 20, bytes = 33 << 10;
  MemoryPoolOptions opts;
  opts.capacity_bytes = cap;
  MultiStreamMemoryPool pool(device, opts);
  auto weights = pool.allocator(a, AllocationLifetime::Persistent);
  {
    ExecutionContext ctx{device, a, 1, weights.get()};
    auto weight = ctx.workspace(bytes);
    auto* p = pool.allocate(bytes, a);
    check(weight.data() == p + cap - bytes &&
          pool.stats().active_bytes == 2 * bytes);
    pool.release(p);
    auto* full = pool.allocate(cap - bytes, b);
    check(full == p);
    try {
      pool.allocate(1, a);
      check(false);
    } catch (const std::bad_alloc&) {
    }
    pool.release(full);
  }
  pool.trim();
  check(pool.stats().fragments == 1 && pool.stats().largest_free == cap);
  for (auto policy : {MemoryPoolPolicy::Arena, MemoryPoolPolicy::Direct}) {
    MultiStreamMemoryPool transfers(device, {policy, cap});
    check(!transfers.allocate(0, a));
    auto* first = transfers.allocate(cap, a);
    if (a) check(r::MemsetAsync(first, 53, cap, a) == r::kSuccess);
    transfers.record_use(first, b);
    transfers.record_use(first, b);
    transfers.acquire(first, a);
    transfers.release(first);
    check(!transfers.stats().active_bytes);
    if (policy == MemoryPoolPolicy::Arena) {
      auto* next = transfers.allocate(cap, b);
      check(next == first);
      transfers.release(next);
    } else {
      check(!transfers.stats().fragments && !transfers.stats().capacity_bytes);
    }
    transfers.trim();
    check(!transfers.free_diagnostics().ambiguous_blocks);
  }
  if (a != b) {
    for (auto reuse : {StreamReuse::LocalFirst, StreamReuse::AllowHandoff}) {
      opts.reuse = reuse;
      MultiStreamMemoryPool choices(device, opts);
      auto* first = choices.allocate(bytes, a);
      choices.release(first);
      auto* second = choices.allocate(bytes, b);
      check((second == first) == (reuse == StreamReuse::AllowHandoff));
      choices.release(second);
    }
  }
  opts.small_region_bytes = 4096;
  MultiStreamMemoryPool partition(device, opts);
  auto tiny = partition.allocate_shared(1, a);
  auto big = partition.allocate_shared(cap - 4096, b);
  try {
    (void)partition.allocate_shared(1, a, AllocationLifetime::Persistent);
    check(false);
  } catch (const std::bad_alloc&) {
  }
  check(partition.stats().layout_misses == 1 &&
        partition.stats().free_bytes == 3840);
  auto extra = partition.allocate_shared(3840, a);
  check(tiny.get() + 4096 == big.get() && extra.get() == tiny.get() + 256);
}
}  // namespace
int main(int argc, char** argv) {
  if (test::RunHostTests(argc, argv)) {
    DeviceGuard guard(Device::Type::kCpu, 0, true);
    fragmentation();
    exercise({}, nullptr, nullptr);
    return 0;
  }
  Device d(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(d.type())) return status;
  DeviceGuard guard(d.type(), d.index(), true);
  r::Stream a{}, b{}, c{};
  check(r::StreamCreate(&a) == r::kSuccess &&
        r::StreamCreate(&b) == r::kSuccess &&
        r::StreamCreate(&c) == r::kSuccess);
  exercise(d, a, b);
  local_first(d, a, b, c);
  check(r::StreamDestroy(a) == r::kSuccess &&
        r::StreamDestroy(b) == r::kSuccess &&
        r::StreamDestroy(c) == r::kSuccess);
}
