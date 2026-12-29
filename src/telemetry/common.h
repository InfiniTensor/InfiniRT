#ifndef INFINI_RT_TELEMETRY_COMMON_H_
#define INFINI_RT_TELEMETRY_COMMON_H_

#include <dlfcn.h>
#include <infini/rt/telemetry.h>

#include <chrono>

namespace infini::rt::telemetry::detail {
// Update when appending metric IDs. Public enum values and layouts remain
// frozen.
inline constexpr std::size_t kMetricCacheSize =
    static_cast<std::size_t>(MetricId::kMemoryUtilizationRatio) + 1;

inline std::uint64_t Now() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

inline bool ValidPercent(unsigned value) { return value <= 100; }
inline double PercentRatio(unsigned value) { return value / 100.0; }

template <typename T>
T Symbol(void* library, const char* name) {
  return reinterpret_cast<T>(dlsym(library, name));
}
}  // namespace infini::rt::telemetry::detail
#endif
