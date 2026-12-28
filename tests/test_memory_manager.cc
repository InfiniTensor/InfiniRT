#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/memory_manager.h>
#include <infini/rt/stream_memory_pool.h>

#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../src/private_pool_retirement.h"
#include "device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;

void check(bool ok) {
  if (!ok) throw std::runtime_error("memory manager invariant failed");
}
template <class E, class F>
void rejects(F f) {
  try {
    f();
  } catch (const E&) {
    return;
  }
  throw std::runtime_error("operation should have failed");
}

// External policy with one fixed slot and no dependency on any pool policy.
// It reuses the slot only on the same stream.
struct Slot final : MemoryStrategy {
  std::shared_ptr<std::byte> slab;
  r::Stream stream;
  std::atomic<bool> busy{false};
  bool& destroyed;
  Slot(std::shared_ptr<std::byte> p, r::Stream s, bool& done)
      : slab(std::move(p)), stream(s), destroyed(done) {}
  ~Slot() override { destroyed = true; }
  std::size_t alignment_bytes() const noexcept override { return 512; }
  std::shared_ptr<std::byte> allocate(std::size_t n, r::Stream s,
                                      AllocationLifetime) override {
    if (n > 4096 || s != stream || busy.exchange(true)) throw std::bad_alloc();
    return {slab.get(), [this](std::byte*) noexcept { busy = false; }};
  }
};

// Pre-automatic callers passed 80 by value, including MemoryManager(d).
void mixed_defaults(Device d, r::Stream stream) {
  MemoryPoolOptions previous;
  previous.free_percent = 80;
  auto verify = [&](MemoryManager& manager, MultiStreamMemoryPool& pool) {
    auto client = manager.bind(stream);
    const auto before = pool.stats();
    auto* p = client.allocate_raw(4096);
    check(pool.stats().active_allocations == 1 &&
          manager.stats().device_reserved_bytes ==
              before.device_reserved_bytes);
    client.release(p);
    check(!pool.stats().active_allocations);
  };
  {
    MultiStreamMemoryPool pool(d, {});
    MemoryManager manager(d, previous);
    verify(manager, pool);
    auto conflict = [&](MemoryPoolOptions o) {
      rejects<std::invalid_argument>([&] { MemoryManager bad(d, o); });
    };
    auto o = previous;
    o.free_percent = 75;
    conflict(o);
    o = previous;
    o.reserve_bytes = 1024;
    conflict(o);
    o = previous;
    o.alignment_bytes = 512;
    conflict(o);
    o = previous;
    o.device_budget_bytes = 65536;
    conflict(o);
    o = previous;
    o.capacity_bytes = 65536;
    conflict(o);
  }
  {
    MemoryManager manager(d, previous);
    MultiStreamMemoryPool pool(d, {});
    verify(manager, pool);
  }
  {
    MemoryManager manager(d);
    MultiStreamMemoryPool pool(d, previous);
    verify(manager, pool);
  }
  {
    MemoryManager manager(d, {MemoryPoolPolicy::Arena, 65536});
    rejects<std::invalid_argument>(
        [&] { MultiStreamMemoryPool bad(d, previous); });
  }
}

void isolation(Device d, r::Stream s, r::Stream other) {
  constexpr std::size_t n = 4096;
  MemoryPoolOptions options;
  options.capacity_bytes = 3 * n;
  options.alignment_bytes = n;
  MemoryManager arena(d, options);
  MemoryManager peer(d);
  auto lm = arena.bind("lm", s);
  auto train = peer.bind("train", other);
  auto* l = lm.allocate_raw(n);
  auto* middle = train.allocate_raw(n);
  auto* right = lm.allocate_raw(n);
  check(l + n == middle && middle + n == right &&
        reinterpret_cast<uintptr_t>(l) % n == 0);
  check(peer.stats().active_allocations == 3 && lm.stats().live_bytes == 2 * n);
  rejects<std::invalid_argument>([&] { lm.release(middle); });
  rejects<std::bad_alloc>([&] { train.allocate_raw(1); });
  check(train.stats().failures == 1 && lm.stats().failures == 0);
  auto reserved = arena.stats().device_reserved_bytes;
  for (auto policy : {MemoryPoolPolicy::OnDemand, MemoryPoolPolicy::Direct}) {
    MemoryPoolOptions private_options{policy};
    private_options.alignment_bytes = 512;
    MemoryManager first(d, private_options), second(d, private_options);
    auto a = first.bind("same", s);
    auto b = second.bind("same", s);
    auto* p = a.allocate_raw(33);
    rejects<std::invalid_argument>([&] { b.release(p); });
    second.trim();
    check(first.stats().active_allocations == 1 &&
          second.stats().active_allocations == 0);
    check(!first.stats().device_reserved_bytes &&
          !second.stats().device_reserved_bytes);
    check(arena.stats().device_reserved_bytes == reserved &&
          arena.stats().active_allocations == 3);
    a.release(p);
    first.trim();
    check(!first.stats().active_allocations);
  }
  lm.release(l);
  lm.release(right);
  train.release(middle);
  rejects<std::invalid_argument>([&] { train.release(middle); });
  check(arena.stats().largest_free == 3 * n);
  auto whole = train.allocate_shared(3 * n);
  check(whole.get() == l);
  whole.reset();
  check(!arena.stats().active_allocations);
  {
    auto detached = arena.bind("temporary", other);
    auto* x = detached.allocate_raw(n);
    auto* y = detached.allocate_raw(n);
    auto* z = detached.allocate_raw(n);
    MultiStreamMemoryPool bare(d, options);
    rejects<std::invalid_argument>([&] { bare.release(x); });
    detached.release(y);
    check(x != z && arena.stats().active_allocations == 2);
    // Dropping the last handle must unlink both nonadjacent raw blocks.
  }
  check(!arena.stats().active_allocations &&
        arena.stats().largest_free == 3 * n);
  {
    auto both = arena.bind("mixed", s);
    auto* raw = both.allocate_raw(77);
    auto lease = both.allocate_shared(123);
    auto mixed = both.stats();
    check(mixed.live_bytes == 200 && mixed.peak_bytes == 200 &&
          mixed.live_allocations == 2);
    both.release(raw);
    check(both.stats().live_bytes == 123);
    lease.reset();
    check(both.stats().live_bytes == 0 && both.stats().peak_bytes == 200);
  }
  auto limited = arena.bind("limited", s, AllocationLifetime::Temporary, 64);
  check(!limited.allocate_raw(0) && limited.allocate(d, 0).valid());
  auto* capped = limited.allocate_raw(64);
  rejects<std::bad_alloc>([&] { limited.allocate_shared(1); });
  limited.release(capped);
  auto retained = [&] {
    auto x = Tensor::empty(d, {{4, 4}, DataType::kFloat32}, &limited);
    return x.storage().region(5, 1);
  }();
  rejects<std::bad_alloc>([&] { limited.allocate_raw(1); });
  check(limited.stats().live_bytes == 64 && !train.stats().live_bytes);
  auto copy = lm;
  auto* p = copy.allocate_raw(1);
  lm.release(p);
  check(!copy.stats().live_allocations);
  if (d.type() == Device::Type::kCpu) {
    std::vector<std::thread> threads;
    for (int i = 0; i < 6; ++i)
      threads.emplace_back([limited] {
        for (int j = 0; j < 100; ++j)
          rejects<std::bad_alloc>([&] { limited.allocate_raw(1); });
      });
    for (auto& t : threads) t.join();
    check(limited.stats().failures == 602);
    auto shared = arena.bind("concurrent", s);
    threads.clear();
    for (int i = 0; i < 4; ++i)
      threads.emplace_back([shared] {
        for (int j = 0; j < 500; ++j) {
          try {
            auto* x = shared.allocate_raw(1);
            shared.release(x);
          } catch (const std::bad_alloc&) { /* bounded arena */
          }
        }
      });
    for (auto& t : threads) t.join();
    check(!shared.stats().live_bytes && shared.stats().peak_bytes > 0);
  }
}

void custom(Device d, r::Stream s) {
  MemoryPoolOptions options{MemoryPoolPolicy::Direct};
  options.alignment_bytes = 512;
  MultiStreamMemoryPool backing(d, options);
  bool gone = false;
  {
    auto slice = [&] {
      auto m = MemoryManager::custom(
          d, std::make_unique<Slot>(backing.allocate_shared(4096, s), s, gone));
      auto client = m.bind("external", s);
      auto ptr = client.allocate_raw(27);
      rejects<std::bad_alloc>([&] { client.allocate_shared(1); });
      client.release(ptr);
      ExecutionContext ctx{d, s, 1, &client};
      auto w = ctx.workspace(128);
      check(w.data() == ptr && client.stats().live_bytes == 128);
      w.record_stream(s);
      if (s) {
        r::Stream other{};
        check(r::StreamCreate(&other) == r::kSuccess);
        rejects<std::logic_error>([&] { w.record_stream(other); });
        check(r::StreamDestroy(other) == r::kSuccess);
      }
      return w.region(1, 3);
    }();
    check(!gone && slice.valid());
  }
  check(gone && !backing.stats().active_allocations);
  rejects<std::invalid_argument>([&] { MemoryManager::custom(d, nullptr); });
}

// Simulate failed last-owner cleanup without injecting errors into a live SDK.
struct FailedPool {
  Device device_;
  r::GraphContext context{};
  detail::PrivatePoolRetirement<FailedPool> private_retirement;
  int attempts = 0;
  static void reclaim(FailedPool* f) {
    if (!f->attempts++) f->private_retirement.retain(f);
  }
};
void retries() {
  FailedPool a, b;
  auto direct = MemoryPoolPolicy::Direct, demand = MemoryPoolPolicy::OnDemand;
  a.private_retirement.bind(direct);
  b.private_retirement.bind(demand);
  a.private_retirement.retain(&a);
  b.private_retirement.retain(&b);
  for (auto p : {direct, direct, demand, demand}) {
    check(detail::PrivatePoolRetirement<FailedPool>::retry({}, nullptr, p) ==
          r::kSuccess);
    if (p == direct) check(!b.attempts);
  }
  check(a.attempts == 2 && b.attempts == 2);
}
}  // namespace
int main(int argc, char** argv) {
  Device d(test::RunHostTests(argc, argv)
               ? Device::Type::kCpu
               : r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(d.type())) return status;
  DeviceGuard guard(d.type(), d.index(), true);
  r::Stream a{}, b{};
  check(r::StreamCreate(&a) == r::kSuccess &&
        r::StreamCreate(&b) == r::kSuccess);
#ifndef _WIN32
  // No explicit policy may depend on parsing implicit defaults.
  setenv("INFINIRT_MEMORY_POLICY", "invalid-default", 1);
#endif
  if (d.type() == Device::Type::kCpu) mixed_defaults(d, a);
  isolation(d, a, b);
  {
    MemoryManager bounded(d, {MemoryPoolPolicy::Arena, 65536});
    StreamMemoryPool single(d, MemoryPoolPolicy::Arena);
    auto* p = single.allocate(17);
    single.deallocate(p);
  }
  custom(d, a);
  retries();
  check(r::StreamDestroy(a) == r::kSuccess &&
        r::StreamDestroy(b) == r::kSuccess);
}
