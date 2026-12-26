#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

#include "../src/pool_space.h"

namespace {
using namespace infini::rt;

void check(bool ok) {
  if (!ok) throw std::runtime_error("workspace reuse invariant");
}

void short_lived() {
  constexpr std::size_t capacity = 8192;
  Device device(Device::Type::kCpu);
  DeviceGuard guard(device.type(), 0, true);
  MultiStreamMemoryPool pool(device, {MemoryPoolPolicy::Arena, capacity});
  auto allocator = pool.allocator(nullptr);
  ExecutionContext ctx{device, nullptr, 1, allocator.get()};
  auto* base = pool.allocate(capacity, nullptr);
  pool.release(base);
  for (auto bytes : {511, 257, 512, 1025, 1536, 4096, 4095}) {
    auto work = ctx.workspace(bytes, 256);
    check(work.data() == base && work.capacity() == std::size_t(bytes));
    std::memset(work.mutable_data(), 0x5a, bytes);
  }
  // A persistent request of the exact same size still takes the high end.
  {
    auto high = pool.allocate_shared(4095, nullptr,
                                     AllocationLifetime::Persistent);
    check(high.get() == base + 4096);
    std::memset(high.get(), 0xc3, 4095);
    auto view = [&] {
      auto low = ctx.workspace(4096, 256);
      std::memset(low.mutable_data(), 0x42, 4096);
      return low.region(1, 4094);
    }();
    try {
      (void)ctx.workspace(1);
      check(false);
    } catch (const std::bad_alloc&) {
    }
    check(view.data() == base + 1);
    check(std::all_of(base, base + 4096,
                      [](auto b) { return b == std::byte{0x42}; }));
    check(std::all_of(high.get(), high.get() + 4095,
                      [](auto b) { return b == std::byte{0xc3}; }));
  }
  auto* p = pool.allocate(257, nullptr);
  pool.release(p);
  const auto s = pool.stats();
  check(!s.active_allocations && !s.requested_bytes && !s.active_bytes &&
        s.peak_bytes == capacity && s.fragments == 1 && !s.pending_bytes &&
        s.ready_bytes == capacity && s.largest_free == capacity &&
        s.capacity_misses == 1 && !s.layout_misses);
  pool.trim();
  check(pool.stats().device_reserved_bytes == s.device_reserved_bytes);
}

// Replay a composite claim with distinct stream identities. No fake stream
// is passed to the runtime. Simulate a failed wait and retry the same run.
void failed_join() {
  using Space = detail::PoolSpace;
  std::array<std::byte, 512> data{};
  int ids[4]{};
  auto stream = [&](int i) { return reinterpret_cast<Space::Stream>(&ids[i]); };
  Space space;
  auto& region = space.general;
  region.init(data.data(), data.size());
  Space::Block* previous = nullptr;
  for (int i = 0; i < 2; ++i) {
    auto* b = space.new_edge(data.data() + 256 * i, 256, region);
    b->primary = stream(i);
    b->lane = Space::retain(region, b->primary);
    b->readers.push_back(stream(2));
    b->before = previous;
    if (previous) previous->after = b;
    previous = b;
    space.publish(*b);
  }
  for (bool fail : {true, false}) {
    auto* run = region.available(512, stream(3), false);
    check(run && run->ptr == data.data());
    auto selected = Space::claim(*run, 512, false, stream(3));
    check(selected.wait && !region.pending_bytes);
    struct WaitFailure {};
    try {
      selected.order(
          stream(3), [](auto&, auto) { check(false); },
          [&](const auto& sources) {
            check(sources.size() == 3 && sources.count(stream(0)) &&
                  sources.count(stream(1)) && sources.count(stream(2)));
            for (int i = 0; i < 4; ++i)
              check(!region.available(1, stream(i), true));
            if (fail) throw WaitFailure{};
          });
    } catch (const WaitFailure&) {
      space.rollback(selected);
      check(region.pending_bytes == 512 && region.largest() == 512);
      continue;
    }
    auto& result = space.commit(selected, 512, false, stream(3));
    check(!fail && result.primary == stream(3) && result.readers.empty() &&
          result.size == 512 && space.blocks.size() == 1);
    Space::drop(result);
  }
}
}  // namespace

int main() {
  short_lived();
  failed_join();
}
