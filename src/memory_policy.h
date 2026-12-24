#pragma once

#include <infini/rt/multistream_memory_pool.h>

#include <algorithm>
#include <stdexcept>

#include "event_ops.h"
#include "stream_dependency.h"

namespace infini::rt::detail {
// The reservation is a one-time decision. Never borrow a user's headroom
// as a hidden fallback after exhaustion or fragmentation.
inline std::size_t ReservationSize(Device d, const MemoryPoolOptions& o) {
  constexpr std::size_t alignment = 256;
  auto bytes = o.capacity_bytes;
  if (!bytes && d.type() == Device::Type::kCpu)
    bytes = 64u << 20;  // Host pools do not reserve a fraction of system RAM.
  if (!bytes || o.reserve_bytes) {
    std::size_t free = 0, total = 0;
    Check(runtime::MemGetInfo(&free, &total),
          "pool capacity unavailable, specify capacity_bytes");
    free = std::min(free, total);
    if (free <= o.reserve_bytes) throw std::bad_alloc();
    if (!bytes) {
      if (o.free_percent == 0 || o.free_percent > 100)
        throw std::invalid_argument("invalid free memory percentage");
      bytes = std::min(
          free - o.reserve_bytes,
          free / 100 * o.free_percent + free % 100 * o.free_percent / 100);
    } else if (bytes > free - o.reserve_bytes) {
      throw std::bad_alloc();
    }
  }
  bytes -= bytes % alignment;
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
                                std::size_t previous) {
  if (!previous || requested <= previous) return {requested};
  const auto target =
      previous <= SIZE_MAX / 2 ? std::max(requested, previous * 2) : requested;
  if (!CanRecoverAllocation(device.type())) {
    std::size_t free = 0, total = 0;
    if (runtime::MemGetInfo(&free, &total) != runtime::kSuccess ||
        std::min(free, total) < target)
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
                 std::size_t bytes)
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
    if (small_bytes && (small_bytes >= capacity || small_bytes % 256 ||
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
