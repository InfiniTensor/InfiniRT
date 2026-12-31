// CPU-only. Interpose only physical allocation, retaining the production
// OnDemand spatial index, error classification, drain and shared leases.
#include <infini/rt/multistream_memory_pool.h>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <utility>

#include "../src/event_ops.h"
#include "../src/native_memory.h"

namespace {
using namespace infini::rt;
using Host = runtime::Runtime<Device::Type::kCpu>;
constexpr std::size_t unit = 256, root = 16 * unit;
struct Slot {
  alignas(unit) std::byte data[root];
  std::size_t size = 0;
};
struct Backend {
  Slot slots[2];
  std::size_t limit = 2 * root, used = 0, last = 0;
  unsigned attempts = 0, frees = 0;
  runtime::Error fault = runtime::kSuccess;
};
Backend sdk;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
}  // namespace

namespace infini::rt::runtime {
Error NativeMalloc(void** ptr, std::size_t bytes) {
  ++sdk.attempts;
  sdk.last = bytes;
  *ptr = nullptr;
  if (sdk.fault) return std::exchange(sdk.fault, kSuccess);
  if (bytes > sdk.limit - sdk.used) return Host::kErrorMemoryAllocation;
  for (auto& slot : sdk.slots) {
    if (slot.size) continue;
    check(bytes && bytes <= sizeof(slot.data), "invalid segment size");
    slot.size = bytes;
    sdk.used += bytes;
    *ptr = slot.data;
    return kSuccess;
  }
  return Host::kErrorMemoryAllocation;
}

Error NativeFree(void* ptr) {
  for (auto& slot : sdk.slots) {
    if (ptr != slot.data || !slot.size) continue;
    ++sdk.frees;
    sdk.used -= std::exchange(slot.size, 0);
    std::memset(slot.data, 0xdd, sizeof(slot.data));
    return kSuccess;
  }
  std::terminate();  // Interior address, foreign segment or double free.
}
}  // namespace infini::rt::runtime

namespace {
void expect_failure(MultiStreamMemoryPool& pool, runtime::Error expected,
                    unsigned attempts) {
  auto start = sdk.attempts;
  try {
    (void)pool.allocate_shared(root, nullptr);
  } catch (const detail::NativeError& e) {
    check(e.status == expected, "wrong native status");
    check(sdk.attempts == start + attempts &&
              (expected != Host::kErrorMemoryAllocation || sdk.last == root),
          "wrong retry count or final request size");
    return;
  }
  throw std::runtime_error("missing native error");
}

void whole_segment() {
  sdk.limit = root + unit;
  MultiStreamMemoryPool pool(Device{}, {MemoryPoolPolicy::OnDemand});
  auto live = pool.allocate_shared(unit, nullptr);
  auto idle = pool.allocate_shared(12 * unit, nullptr);
  std::memset(live.get(), 0x55, unit);
  idle.reset();
  sdk.fault = Host::kErrorInvalidValue;
  // A non-OOM must not evict the idle segment or silently retry.
  expect_failure(pool, sdk.fault, 1);
  check(!sdk.frees && pool.stats().free_bytes == 12 * unit, "spurious trim");
  const auto start = sdk.attempts;
  auto large = pool.allocate_shared(root, nullptr);
  check(sdk.attempts == start + 2 && sdk.frees == 1 && sdk.last == root,
        "expected one drain followed by exact retry");
  std::memset(large.get(), 0, root);
  for (std::size_t i = 0; i < unit; ++i)
    check(live.get()[i] == std::byte{0x55}, "damaged live neighbour");
  expect_failure(pool, Host::kErrorMemoryAllocation, 2);
  check(sdk.frees == 1 && sdk.used == sdk.limit, "evicted live segment");
}

void pinned_tails() {
  MultiStreamMemoryPool pool(Device{}, {MemoryPoolPolicy::OnDemand});
  auto one = pool.allocate_shared(root, nullptr);
  auto two = pool.allocate_shared(root, nullptr);
  one.reset();
  two.reset();
  auto a = pool.allocate_shared(unit - 1, nullptr);
  auto tail = pool.allocate_shared(root - unit, nullptr);
  auto b = pool.allocate_shared(unit, nullptr);
  tail.reset();
  // A misaligned alias alone pins the first segment.
  std::shared_ptr<std::byte> view(a, a.get() + 1);
  a.reset();
  std::memset(view.get(), 0x71, unit - 2);
  std::memset(b.get(), 0x72, unit);
  expect_failure(pool, Host::kErrorMemoryAllocation, 2);
  const auto s = pool.stats();
  check(!sdk.frees && s.active_allocations == 2 &&
            s.requested_bytes == 2 * unit - 1 &&
            s.free_bytes == 2 * (root - unit) && s.largest_free == root - unit,
        "drain combined disjoint segments or lost a pinned tail");
  for (std::size_t i = 0; i < unit - 2; ++i)
    check(view.get()[i] == std::byte{0x71}, "lost alias after failed retry");
  view.reset();
  const auto start = sdk.attempts;
  auto rebound = pool.allocate_shared(root, nullptr);
  check(sdk.attempts == start, "failed to coalesce after last alias");
  std::memset(rebound.get(), 0, root);
  for (std::size_t i = 0; i < unit; ++i)
    check(b.get()[i] == std::byte{0x72}, "overlapping rebound allocation");
  rebound.reset();
  pool.trim();
  check(sdk.frees == 1 && sdk.used == root, "trim released a partial segment");
  b.reset();
  pool.trim();
  check(!pool.stats().fragments, "retained empty segment");
}

void split_boundary() {
  check(setenv("INFINIRT_ON_DEMAND_SPLIT_BYTES", "4096", 1) == 0,
        "cannot set split boundary");
  {
    MultiStreamMemoryPool pool(Device{}, {MemoryPoolPolicy::OnDemand});
    auto large = pool.allocate_shared(root, nullptr);
    auto* base = large.get();
    large.reset();
    auto small = pool.allocate_shared(unit - 1, nullptr);
    check(small.get() != base && pool.stats().largest_free == root,
          "small lease pinned an idle segment");
    const auto start = sdk.attempts;
    large = pool.allocate_shared(root - 1, nullptr);
    check(large.get() == base && sdk.attempts == start,
          "aligned boundary lost exact reuse");
    small.reset();
    large.reset();
    pool.trim();
    check(!sdk.used, "retained split classes");
    auto warm = pool.allocate_shared(10 * unit, nullptr);
    warm.reset();
    auto next = pool.allocate_shared(12 * unit, nullptr);
    check(sdk.last == root - unit, "growth did not stop below split boundary");
    const auto attempts = sdk.attempts;
    auto tail = pool.allocate_shared(3 * unit, nullptr);
    check(tail.get() == next.get() + 12 * unit && sdk.attempts == attempts,
          "aligned growth tail was not reused");
  }
  {
    sdk.limit = root;
    MultiStreamMemoryPool pool(Device{}, {MemoryPoolPolicy::OnDemand});
    pool.release(pool.allocate(root, nullptr));
    const auto start = sdk.attempts;
    auto small = pool.allocate_shared(unit, nullptr);
    check(sdk.attempts == start + 2 && sdk.used == unit,
          "protected segment could not be evicted on pressure");
  }
  for (auto* value : {"", "0", "-1", "1k", "18446744073709551616"}) {
    check(setenv("INFINIRT_ON_DEMAND_SPLIT_BYTES", value, 1) == 0,
          "cannot set invalid split boundary");
    try {
      MultiStreamMemoryPool pool(Device{}, {MemoryPoolPolicy::OnDemand});
      check(false, "accepted invalid split boundary");
    } catch (const std::invalid_argument&) {
    }
  }
  // An invalid OnDemand setting cannot affect other allocation policies.
  for (auto reuse : {StreamReuse::LocalFirst, StreamReuse::AllowHandoff}) {
    MemoryPoolOptions options{MemoryPoolPolicy::OnDemand};
    options.reuse = reuse;
    MultiStreamMemoryPool pool(Device{}, options);
    pool.release(pool.allocate(unit, nullptr));
  }
  {
    MultiStreamMemoryPool pool(Device{}, {MemoryPoolPolicy::Direct});
    pool.release(pool.allocate(unit, nullptr));
  }
  {
    MultiStreamMemoryPool pool(Device{}, {MemoryPoolPolicy::Arena, root / 2});
    pool.release(pool.allocate(unit, nullptr));
  }
  check(unsetenv("INFINIRT_ON_DEMAND_SPLIT_BYTES") == 0,
        "cannot clear split boundary");
}

}  // namespace

int main() {
  whole_segment();
  check(!sdk.used && sdk.frees == 3, "whole segment leak");
  sdk = {};
  pinned_tails();
  check(!sdk.used && sdk.frees == 2, "pinned segment leak");
  sdk = {};
  split_boundary();
  check(!sdk.used, "protected segment leak");
}
