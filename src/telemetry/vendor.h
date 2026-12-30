#ifndef INFINI_RT_TELEMETRY_VENDOR_H_
#define INFINI_RT_TELEMETRY_VENDOR_H_

#include <dlfcn.h>

#include "batch.h"

namespace infini::rt::telemetry::detail {

inline bool ValidPercent(unsigned value) { return value <= 100; }
inline double PercentRatio(unsigned value) { return value / 100.0; }

template <typename T>
T Symbol(void* library, const char* name) {
  return reinterpret_cast<T>(dlsym(library, name));
}

inline void SetThroughput(MetricResult& out, MetricStatus status, int error,
                          unsigned kb_per_second) {
  out.status = status;
  out.backend_error = error;
  out.observation_time_ns = Now();
  if (status == MetricStatus::kSuccess) {
    out.type = ValueType::kUint64;
    out.uint64_value = kb_per_second * 1000ULL;
  }
}

}  // namespace infini::rt::telemetry::detail

#endif
