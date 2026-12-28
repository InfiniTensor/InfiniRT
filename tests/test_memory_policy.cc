#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/stream_memory_pool.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "../src/segment_provider.h"
#include "device_probe.h"

using namespace infini::rt;
namespace r = infini::rt::runtime;
namespace {
#define check(ok)                             \
  do {                                        \
    if (!(ok)) throw std::runtime_error(#ok); \
  } while (false)

void fragmentation(MemoryPoolPolicy policy) {
  constexpr std::size_t capacity = 2 << 20;
  MultiStreamMemoryPool pool({}, {policy, capacity});
  auto initial = pool.allocate(capacity, nullptr);
  pool.release(initial);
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

void pressure(Device device, r::Stream a, r::Stream b) {
  constexpr std::size_t n = 4096;
  MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, 4 * n});
  auto* first = pool.allocate(n, a);
  auto* second = pool.allocate(n, b);
  auto* third = pool.allocate(n, a);
  auto* fourth = pool.allocate(n, b);
  auto miss = [&](std::size_t bytes) {
    try {
      pool.allocate(bytes, b);
      check(false);
    } catch (const std::bad_alloc&) {
    }
  };
  miss(1);
  check(pool.stats().capacity_misses == 1 && !pool.stats().layout_misses);
  check(r::MemsetAsync(first, 71, n, a) == r::kSuccess);
  pool.release(first);
  pool.release(third);
  auto stats = pool.stats();
  check(stats.pending_bytes == 2 * n && stats.free_bytes == 2 * n &&
        stats.largest_free == n);
  miss(2 * n);
  check(pool.stats().layout_misses == 1 && pool.stats().capacity_misses == 1);
  pool.release(second);
  auto* joined = pool.allocate(3 * n, b);
  check(joined == first);
  check(r::StreamSynchronize(b) == r::kSuccess);
  unsigned char value{};
  check(r::Memcpy(&value, joined, 1, r::kMemcpyDeviceToHost) == r::kSuccess &&
        value == 71);
  pool.release(joined);
  pool.release(fourth);
  pool.trim();
  stats = pool.stats();
  check(stats.ready_bytes == 4 * n && !stats.pending_bytes &&
        stats.fragments == 1 && !stats.active_bytes);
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
    if (device.type() != Device::Type::kNvidia &&
        device.type() != Device::Type::kAscend &&
        device.type() != Device::Type::kHygon &&
        device.type() != Device::Type::kCambricon) {
      check(other == only);
      pool.release(other);
      pool.release(live);
      return;
    }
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

void legacy_slices(Device device, r::Stream consumer) {
  constexpr std::size_t mib = 1 << 20;
  {
    StreamMemoryPool pool(device);
    auto* base = pool.allocate(2 * mib);
    check(reinterpret_cast<std::uintptr_t>(base) % 256 == 0);
    pool.deallocate(base);
    auto* left = pool.allocate(1);
    auto* middle = pool.allocate(512);
    auto* right = pool.allocate(2 * mib - 768);
    check(left == base && middle == base + 256 && right == base + 768);
    check(pool.retain_allocation(left) == 256);
    pool.deallocate(left);
    pool.begin_pin_mode();
    check(pool.retain_for_capture(middle));
    check(pool.retain_for_capture(middle));  // Deduplicate within one capture.
    auto first = pool.commit_pin_mode();
    pool.begin_pin_mode();
    check(pool.retain_for_capture(middle));
    pool.cancel_pin_mode();
    pool.begin_pin_mode();
    check(pool.retain_for_capture(middle));
    auto lease = pool.commit_pin_mode();
    first.reset();
    pool.deallocate(middle);
    pool.deallocate(left);
    pool.deallocate(right);
    pool.trim();
    check(pool.pinned_bytes() == 512);
    lease.reset();
    check(pool.allocate(2 * mib) == base);
    pool.deallocate(base);
  }
  MemoryPoolOptions opts{MemoryPoolPolicy::Arena, 10 * mib};
  opts.small_region_bytes = 256 * 1024;
  MultiStreamMemoryPool arena(device, opts);
  StreamMemoryPool client(device);
  auto* weight = client.allocate(4 * mib);
  std::vector<std::byte*> saved;
  for (int i = 0; i < 64; ++i) {
    client.deallocate(client.allocate(2 * mib));
    saved.push_back(client.allocate(1));
    auto s = arena.stats();
    check(s.active_bytes == 4 * mib + saved.size() * 256 &&
          s.requested_bytes == 4 * mib + saved.size() &&
          s.free_bytes == opts.capacity_bytes - s.active_bytes);
  }
  auto* other = arena.allocate(6 * mib - opts.small_region_bytes, consumer);
  arena.release(other);
  for (auto* ptr : saved) client.deallocate(ptr);
  client.deallocate(weight);
  check(arena.stats().free_bytes == opts.capacity_bytes);
  arena.trim();
  check(arena.stats().fragments == 2);
}

void alignment(Device device, r::Stream a, r::Stream b) {
  auto invalid = [](auto create) {
    try {
      create();
      check(false);
    } catch (const std::invalid_argument&) {
    }
  };
  MemoryPoolOptions o{MemoryPoolPolicy::Arena, 8192};
  for (auto n : {0, 96}) {
    o.alignment_bytes = n;
    invalid([&] { MultiStreamMemoryPool bad(device, o); });
    invalid(
        [&] { StreamMemoryPool bad(device, {static_cast<std::size_t>(n)}); });
  }
  for (std::size_t n : {64, 256, 4096}) {
    auto aligned = [n](const void* p) {
      check(p && reinterpret_cast<std::uintptr_t>(p) % n == 0);
    };
    {
      StreamMemoryPool pool(device, {n});
      auto* base = pool.allocate(3 * n);
      aligned(base);
      pool.deallocate(base);
      auto* first = pool.allocate(1);
      auto* tail = pool.allocate(n + 1);
      check(first == base && tail == first + n);
      pool.deallocate(first);
      pool.deallocate(tail);
      check(pool.allocate(3 * n) == base);
      pool.deallocate(base);
      auto* exact = pool.allocate_exact(1);
      aligned(exact);
      pool.deallocate(exact);
    }
    o.alignment_bytes = n;
    o.capacity_bytes = 4 * n + 1;
    o.reuse = StreamReuse::AllowHandoff;
    for (auto policy : {MemoryPoolPolicy::Arena, MemoryPoolPolicy::OnDemand,
                        MemoryPoolPolicy::Direct}) {
      o.policy = policy;
      MultiStreamMemoryPool pool(device, o);
      check(pool.alignment_bytes() == n);
      auto* base = pool.allocate(4 * n, a);
      aligned(base);
      if (a) check(r::MemsetAsync(base, 7, 4 * n, a) == r::kSuccess);
      pool.release(base);
      if (policy == MemoryPoolPolicy::Direct) continue;
      auto* first = pool.allocate(1, a);
      auto* tail = pool.allocate(3 * n, b);
      check(first == base && tail == first + n);
      pool.release(tail);
      pool.release(first);
      auto* whole = pool.allocate(4 * n, b);
      check(whole == base);
      pool.release(whole);
      if (policy != MemoryPoolPolicy::Arena) continue;
      MultiStreamMemoryPool joined(device);
      StreamMemoryPool legacy(device);
      check(joined.alignment_bytes() == n && legacy.alignment_bytes() == n);
      auto* p = legacy.allocate(1);
      aligned(p);
      check(pool.stats().active_bytes == n &&
            pool.stats().capacity_bytes == 4 * n);
      legacy.deallocate(p);
      MemoryPoolOptions mismatch;
      mismatch.alignment_bytes = n * 2;
      invalid([&] { MultiStreamMemoryPool bad(device, mismatch); });
      invalid([&] { StreamMemoryPool bad(device, {n * 2}); });
    }
  }
  o.policy = MemoryPoolPolicy::Arena;
  o.device_budget_bytes = 4 * 4096;
  try {
    MultiStreamMemoryPool bad(device, o);
    check(false);
  } catch (const std::bad_alloc&) {
  }
  o.device_budget_bytes += 4095;
  o.small_region_bytes = 4095;
  invalid([&] { MultiStreamMemoryPool bad(device, o); });
  o.small_region_bytes = 4096;
  MultiStreamMemoryPool pool(device, o);
  check(pool.stats().device_reserved_bytes == o.device_budget_bytes);
  auto small = pool.allocate_shared(1, a);
  auto weight = pool.allocate_shared(1, b, AllocationLifetime::Persistent);
  check(weight.get() == small.get() + 3 * 4096);
  try {
    (void)pool.allocate(SIZE_MAX, a);
    check(false);
  } catch (const std::length_error&) {
  }
}
void exercise(Device device, r::Stream a, r::Stream b) {
  alignment(device, a, b);
  legacy_slices(device, b);
  {
    MemoryPoolOptions options{MemoryPoolPolicy::OnDemand};
    options.reuse = StreamReuse::AllowHandoff;
    MultiStreamMemoryPool pool(device, options);
    auto* weights = pool.allocate(4 << 20, a);
    for (int i = 1; i <= 384; ++i) {
      auto size = (1 << 20) + i * 256;
      auto* p = pool.allocate(size, a);
      check(pool.stats().active_bytes == (4 << 20) + size);
      pool.release(p);
    }
    auto snapshot = pool.stats();
    check(snapshot.fragments <= 3 && snapshot.free_bytes < (4 << 20));
    auto* small = pool.allocate(256, b);
    pool.trim();
    check(pool.stats().active_bytes == (4 << 20) + 256);
    pool.release(small);
    pool.release(weights);
    pool.trim();
    check(!pool.stats().fragments);
  }
  contiguous(device, a, b);
  {
    constexpr std::size_t mib = 1 << 20;
    MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, 10 * mib});
    auto* base = pool.allocate(2 * mib, a);
    for (int i = 0; i < 1024; ++i) {
      check(pool.stats().active_bytes == 2 * mib &&
            pool.stats().free_bytes == 8 * mib);
      pool.release(base);
      check(pool.stats().largest_free == 10 * mib &&
            pool.stats().active_bytes == 0);
      check(pool.allocate(2 * mib, a) == base);
    }
    pool.release(base);
    check(pool.allocate(10 * mib, a) == base);
    pool.release(base);
    check(pool.stats().fragments == 1);
  }
  constexpr std::size_t cap = 1 << 20, bytes = 33 << 10;
  MemoryPoolOptions opts;
  opts.capacity_bytes = cap;
  {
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
  }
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
#ifdef _WIN32
  check(_putenv_s("INFINIRT_ON_DEMAND_SPLIT_BYTES", "") == 0);
#else
  check(unsetenv("INFINIRT_ON_DEMAND_SPLIT_BYTES") == 0);
#endif
  if (test::RunHostTests(argc, argv)) {
    DeviceGuard guard(Device::Type::kCpu, 0, true);
    fragmentation(MemoryPoolPolicy::Arena);
    fragmentation(MemoryPoolPolicy::OnDemand);
    exercise({}, nullptr, nullptr);
#ifndef _WIN32
    // Only automatic OnDemand pools preserve whole segments. The rounded
    // boundary itself remains an exact hit, even with a live small slice.
    constexpr auto key = "INFINIRT_ON_DEMAND_SPLIT_BYTES";
    check(setenv(key, "4096", 1) == 0);
    for (auto reuse : {StreamReuse::Automatic, StreamReuse::LocalFirst}) {
      MemoryPoolOptions options{MemoryPoolPolicy::OnDemand};
      options.reuse = reuse;
      MultiStreamMemoryPool pool({}, options);
      auto* large = pool.allocate(4096, nullptr);
      pool.release(large);
      auto small = pool.allocate_shared(1, nullptr);
      check((small.get() != large) == (reuse == StreamReuse::Automatic));
      if (reuse == StreamReuse::Automatic)
        check(pool.allocate_shared(4095, nullptr).get() == large);
    }
    // A protected segment must not hide the smaller growth history.
    {
      MultiStreamMemoryPool pool({}, {MemoryPoolPolicy::OnDemand});
      pool.release(pool.allocate(4096, nullptr));
      for (auto n = 2048; n < 4096; n += 256)
        pool.release(pool.allocate(n, nullptr));
      check(pool.stats().fragments == 3 &&
            pool.stats().free_bytes == 4096 + 2048 + 3840);
    }
    // Try a same-size peer, a larger fragment and an exact ready tail
    // after skipping the protected block at the head of the local index.
    for (auto tail : {4096, 8192, 256}) {
      MultiStreamMemoryPool pool({}, {MemoryPoolPolicy::OnDemand});
      auto* whole = pool.allocate(4096, nullptr);
      pool.release(pool.allocate(4096 + tail, nullptr));
      auto head = pool.allocate_shared(4096, nullptr);
      if (tail == 256) pool.trim();
      pool.release(whole);
      auto part = pool.allocate_shared(1, nullptr);
      check(part.get() == head.get() + 4096);
      check(pool.allocate_shared(4096, nullptr).get() == whole);
    }
    check(unsetenv(key) == 0);
#endif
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
  if (a && b && a != b) pressure(d, a, b);
  local_first(d, a, b, c);
#ifndef _WIN32
  if (a && b && c && detail::CanRecoverAllocation(d.type())) {
    // An intact segment cannot hide a run spanning two producer streams.
    check(setenv("INFINIRT_ON_DEMAND_SPLIT_BYTES", "4096", 1) == 0);
    MultiStreamMemoryPool pool(d, {MemoryPoolPolicy::OnDemand});
    auto* whole = pool.allocate(4096, a);
    auto* span = pool.allocate(2048, a);
    pool.release(span);
    auto* left = pool.allocate(1024, a);
    auto* right = pool.allocate(1024, a);
    pool.acquire(right, b);
    pool.release(left);
    pool.release(right);
    pool.release(whole);
    auto joined = pool.allocate_shared(2048, c);
    check(joined.get() == span && pool.allocate_shared(4096, a).get() == whole);
    check(unsetenv("INFINIRT_ON_DEMAND_SPLIT_BYTES") == 0);
  }
#endif
  check(r::StreamDestroy(a) == r::kSuccess &&
        r::StreamDestroy(b) == r::kSuccess &&
        r::StreamDestroy(c) == r::kSuccess);
}
