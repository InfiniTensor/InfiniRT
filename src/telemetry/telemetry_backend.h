#ifndef INFINI_RT_TELEMETRY_BACKEND_H_
#define INFINI_RT_TELEMETRY_BACKEND_H_

#include <infini/rt/telemetry.h>

namespace infini::rt::telemetry::detail {

struct QueryContext {
  Device device;

  int device_count;

  std::size_t count;

  MetricResult* results;

  QueryOptions options;
};

// The dispatcher initializes IDs and marks unknown requests as unsupported.
void QueryNvidia(const QueryContext& query);

void QueryCambricon(const QueryContext& query);

void QueryAscend(const QueryContext& query);

void QueryMetax(const QueryContext& query);

void QueryMoore(const QueryContext& query);

void QueryIluvatar(const QueryContext& query);

void QueryHygon(const QueryContext& query);

}  // namespace infini::rt::telemetry::detail

#endif
