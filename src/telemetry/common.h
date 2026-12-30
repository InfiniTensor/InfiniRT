#ifndef INFINI_RT_TELEMETRY_COMMON_H_
#define INFINI_RT_TELEMETRY_COMMON_H_

#include <infini/rt/telemetry.h>

#include <chrono>

namespace infini::rt::telemetry::detail {

// The public metric IDs are contiguous, starting at one.
inline constexpr std::size_t kMetricCacheSize =
    static_cast<std::size_t>(MetricId::kMemoryUtilizationRatio) + 1;

inline bool Known(MetricId id) {
  const auto index = static_cast<std::size_t>(id);
  return index > 0 && index < kMetricCacheSize;
}

inline std::uint64_t Now() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

inline void FailBatch(MetricResult* results, std::size_t count,
                      MetricStatus status, std::int32_t error = 0) {
  for (std::size_t i = 0; i < count; ++i) {
    if (results[i].status != MetricStatus::kQueryFailed) continue;
    results[i].status = status;
    results[i].backend_error = error;
  }
}

}  // namespace infini::rt::telemetry::detail

#endif
