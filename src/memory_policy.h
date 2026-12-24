#pragma once

#include <infini/rt/multistream_memory_pool.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "event_ops.h"
#include "stream_dependency.h"

namespace infini::rt::detail {
// Read once before the first implicit allocation in this runtime.
const MemoryPoolOptions& DefaultMemoryOptions();

// One layout for the SDK segment and every slice carved out of it.
// Account for worst-case base padding in fixed reservations unless the
// driver guarantees the requested alignment. Slices need no extra space.
struct PoolLayout {
  static constexpr std::size_t default_alignment = 256;
  std::size_t alignment;
  std::size_t padding;

  PoolLayout(Device d, std::size_t bytes) : alignment(bytes) {
    if (!bytes || (bytes & (bytes - 1)))
      throw std::invalid_argument("alignment must be a nonzero power of two");
    constexpr std::size_t cuda_alignment = 256;
    padding = d.type() == Device::Type::kNvidia && bytes <= cuda_alignment
                  ? 0
                  : bytes - 1;
  }

  std::size_t down(std::size_t bytes) const noexcept {
    return bytes & ~(alignment - 1);
  }
  static std::size_t add(std::size_t bytes, std::size_t extra) {
    if (bytes > SIZE_MAX - extra)
      throw std::length_error("allocator request exceeds addressable size");
    return bytes + extra;
  }
  std::size_t rounded(std::size_t bytes) const {
    return down(add(bytes, alignment - 1));
  }
  std::size_t physical(std::size_t bytes) const { return add(bytes, padding); }
  std::size_t usable(std::size_t limit) const noexcept {
    return limit > padding ? down(limit - padding) : 0;
  }
  std::size_t offset(void* raw) const noexcept {
    return (-reinterpret_cast<std::uintptr_t>(raw)) & (alignment - 1);
  }
  std::byte* start(void* raw) const {
    auto skip = offset(raw);
    if (!raw || skip > padding)
      throw std::runtime_error("invalid native allocation alignment");
    return static_cast<std::byte*>(raw) + skip;
  }
};

// Prefer a single linear SDK allocation when the driver advertises its
// granularity. This applies to the backing only, never to user slices.
inline std::size_t LinearGranularity([[maybe_unused]] Device device) {
#ifdef WITH_CAMBRICON
  if (device.type() == Device::Type::kCambricon)
    return runtime::Runtime<Device::Type::kCambricon>::
        LinearAllocationGranularity(device.index());
#endif
  return 0;
}

// The reservation is a one-time decision. Never borrow a user's headroom
// as a hidden fallback after exhaustion or fragmentation.
inline std::size_t ReservationSize(Device d, const MemoryPoolOptions& o,
                                   const PoolLayout& layout) {
  auto bytes = layout.down(o.capacity_bytes);
  if (o.capacity_bytes && !bytes)
    throw std::invalid_argument("pool capacity below alignment");
  if (!bytes && d.type() == Device::Type::kCpu)
    bytes = layout.down(
        64u << 20);  // Host pools do not reserve a fraction of system RAM.
  if (!bytes || o.reserve_bytes) {
    std::size_t free = 0, total = 0;
    Check(runtime::MemGetInfo(&free, &total),
          "pool capacity unavailable, specify capacity_bytes");
    free = std::min(free, total);
    if (free <= o.reserve_bytes) throw std::bad_alloc();
    if (!bytes) {
      if (o.free_percent == 0 || o.free_percent > 100)
        throw std::invalid_argument("invalid free memory percentage");
      bytes = layout.usable(std::min(
          free - o.reserve_bytes,
          free / 100 * o.free_percent + free % 100 * o.free_percent / 100));
    } else if (layout.physical(bytes) > free - o.reserve_bytes) {
      throw std::bad_alloc();
    }
  }
  if (!bytes) throw std::invalid_argument("pool capacity below alignment");
  return bytes;
}

// Only protect the last idle block if failed growth can be distinguished
// from an unrelated SDK fault. Unknown backends must use idle memory first.
bool CanRecoverAllocation(Device::Type type);

// Geometric growth is separate from error classification. For drivers
// without attributable OOM errors, only speculate within observed free
// memory. Never consume a driver error to retry an ambiguous allocation.
struct SegmentGrowth {
  std::size_t bytes;
  bool reclaim_idle = false;
};

inline SegmentGrowth PlanGrowth(Device device, std::size_t requested,
                                std::size_t previous,
                                const PoolLayout& layout) {
  if (!previous || requested <= previous) return {requested};
  const auto target = previous <= (SIZE_MAX - layout.padding) / 2
                          ? std::max(requested, previous * 2)
                          : requested;
  if (!CanRecoverAllocation(device.type())) {
    std::size_t free = 0, total = 0;
    if (runtime::MemGetInfo(&free, &total) != runtime::kSuccess ||
        std::min(free, total) < layout.physical(target))
      return {requested, true};
  }
  return {target};
}

// Resolve public choices once. The data path operates on this immutable
// plan. Strategies cannot bypass stream validation or retire live storage.
struct AllocationPlan {
  const MemoryPoolPolicy policy;
  const std::size_t capacity;
  const std::size_t small_bytes;
  const std::size_t small_limit;
  const bool keep_local;
  const bool prefer_handoff;

  AllocationPlan(Device d, const MemoryPoolOptions& o, bool can_query,
                 std::size_t bytes, const PoolLayout& layout)
      : policy(o.policy),
        capacity(bytes),
        small_bytes(o.small_region_bytes),
        small_limit(o.small_request_limit),
        keep_local(
            policy == MemoryPoolPolicy::OnDemand &&
            CanRecoverAllocation(d.type()) &&
            (o.reuse == StreamReuse::LocalFirst ||
             (o.reuse == StreamReuse::Automatic && !ReliableQuery(can_query) &&
              d.type() != Device::Type::kCpu))),
        prefer_handoff(o.reuse == StreamReuse::AllowHandoff) {
    if (policy != MemoryPoolPolicy::Direct &&
        policy != MemoryPoolPolicy::OnDemand && !capacity)
      throw std::invalid_argument("invalid memory policy");
    if (small_bytes &&
        (small_bytes >= capacity || layout.down(small_bytes) != small_bytes ||
         !small_limit || small_limit > small_bytes))
      throw std::invalid_argument("invalid small allocation region");
    if (o.reuse != StreamReuse::Automatic &&
        o.reuse != StreamReuse::LocalFirst &&
        o.reuse != StreamReuse::AllowHandoff)
      throw std::invalid_argument("invalid stream reuse mode");
  }

  bool small(std::size_t bytes, AllocationLifetime lifetime) const {
    return small_bytes && bytes <= small_limit &&
           lifetime == AllocationLifetime::Temporary;
  }
};
}  // namespace infini::rt::detail
