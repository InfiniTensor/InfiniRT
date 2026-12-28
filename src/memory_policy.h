#pragma once

#include <infini/rt/multistream_memory_pool.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "event_ops.h"
#include "extension_capabilities.h"
#include "native_memory.h"
#include "segment_provider.h"
#include "stream_dependency.h"

namespace infini::rt::detail {
// A missing setting returns zero. An explicit value must be positive.
std::size_t ConfiguredBytes(const char* name);

// Read once before the first implicit allocation in this runtime.
const MemoryPoolOptions& ConfiguredMemoryOptions();
const MemoryPoolOptions& DefaultMemoryOptions(Device::Type type);

inline void RequirePoolIdentity(Device::Type type, MemoryPoolPolicy policy) {
  const auto& caps = runtime::MemorySupport(type);
  if (policy != MemoryPoolPolicy::Direct && !caps.has_identity())
    throw NativeError(caps.unsupported, "pool requires allocation identity");
}

inline bool NeedsMemoryInfo(const MemoryPoolOptions& options) {
  return options.policy == MemoryPoolPolicy::Arena &&
         (!options.capacity_bytes || options.reserve_bytes);
}

// Unlike an explicit stream pool, a raw allocation can be used on streams
// the runtime has never seen. Its synchronous Free must fence all of them.
inline MemoryPoolOptions ResolveMemoryOptions(
    const MemoryPoolOptions& options, bool explicit_policy,
    const runtime::MemoryCapabilities& caps) {
  if (options.policy == MemoryPoolPolicy::Direct) return options;
  const char* missing = nullptr;
  if (!caps.has_identity())
    missing = "pool requires allocation identity";
  else if (!caps.device_synchronize)
    missing = "runtime pool requires DeviceSynchronize";
  else if (NeedsMemoryInfo(options) && !caps.memory_info)
    missing = "automatic arena capacity or reserve requires MemGetInfo";
  if (!missing) return options;
  if (explicit_policy) throw NativeError(caps.unsupported, missing);
  return {MemoryPoolPolicy::Direct};
}

// Prefer a single linear SDK allocation when the driver advertises its
// granularity. This applies to the backing only, never to user slices.
inline std::size_t LinearGranularity(Device device) {
  if (device.type() != runtime::generated_detail::kDefaultDeviceType) return 0;
  using Native = runtime::generated_detail::DefaultErrorRuntime;
  return Native::LinearAllocationGranularity(device.index());
}

// Avoid overflowing size_t when sizing a pool from an SDK memory snapshot.
inline std::size_t ArenaTarget(std::size_t free, std::size_t total,
                               unsigned free_percent) {
  if (free_percent > 100)
    throw std::invalid_argument("invalid free memory percentage");
  auto percent = [](std::size_t n, unsigned p) {
    return n / 100 * p + n % 100 * p / 100;
  };
  if (free_percent) return percent(free, free_percent);
  // Leave room for late SDK allocations on an already occupied device.
  return std::min(percent(total, 90), percent(free, 95));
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
      bytes = layout.usable(std::min(free - o.reserve_bytes,
                                     ArenaTarget(free, total, o.free_percent)));
    } else if (layout.physical(bytes) > free - o.reserve_bytes) {
      throw std::bad_alloc();
    }
  }
  if (!bytes) throw std::invalid_argument("pool capacity below alignment");
  return bytes;
}

// Resolve public choices once. The data path operates on this immutable
// plan. Strategies cannot bypass stream validation or retire live storage.
struct AllocationPlan {
  const MemoryPoolPolicy policy;
  const bool recoverable;
  const bool keep_local;
  const bool prefer_handoff;
  const std::size_t capacity;
  const std::size_t small_bytes;
  const std::size_t small_limit;
  const std::size_t split_boundary;

  AllocationPlan(Device d, const MemoryPoolOptions& o, bool can_query,
                 std::size_t bytes, const PoolLayout& layout)
      : policy(o.policy),
        recoverable(policy == MemoryPoolPolicy::OnDemand &&
                    CanRecoverAllocation(d.type())),
        keep_local(recoverable && (o.reuse == StreamReuse::LocalFirst ||
                                   (o.reuse == StreamReuse::Automatic &&
                                    !ReliableQuery(can_query) &&
                                    d.type() != Device::Type::kCpu))),
        prefer_handoff(o.reuse == StreamReuse::AllowHandoff),
        capacity(bytes),
        small_bytes(o.small_region_bytes),
        small_limit(o.small_request_limit),
        split_boundary(recoverable && o.reuse == StreamReuse::Automatic
                           ? ConfiguredBytes("INFINIRT_ON_DEMAND_SPLIT_BYTES")
                           : 0) {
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
