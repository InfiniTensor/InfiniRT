#pragma once

#include <infini/rt.h>

#include <cstddef>

namespace infini::rt {

// Arena shares a fixed reservation. Direct bypasses caching. OnDemand
// grows native segments as needed.
enum class MemoryPoolPolicy { Arena, Direct, OnDemand };

// Cumulative native free calls whose outcome could not be determined.
// These blocks may already have been freed. Their addresses are never
// retried or reused by the pool without a fresh native allocation.
struct PoolFreeDiagnostics {
  std::size_t ambiguous_blocks = 0;
  std::size_t ambiguous_bytes = 0;
  runtime::Error last_error = runtime::kSuccess;
};

}  // namespace infini::rt
