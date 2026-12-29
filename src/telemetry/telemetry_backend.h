#ifndef INFINI_RT_TELEMETRY_BACKEND_H_
#define INFINI_RT_TELEMETRY_BACKEND_H_
#include <infini/rt/telemetry.h>
namespace infini::rt::telemetry::detail {
QueryStatus QueryNvidia(const Device&, const MetricRequest*, std::size_t,
                        MetricResult*);
QueryStatus QueryAscend(const Device&, const MetricRequest*, std::size_t,
                        MetricResult*);
QueryStatus QueryMoore(const Device&, const MetricRequest*, std::size_t,
                       MetricResult*);
QueryStatus QueryIluvatar(const Device&, const MetricRequest*, std::size_t,
                          MetricResult*);
QueryStatus QueryMetax(const Device&, const MetricRequest*, std::size_t,
                       MetricResult*);
QueryStatus QueryThead(const Device&, const MetricRequest*, std::size_t,
                       MetricResult*);
QueryStatus QueryHygon(const Device&, const MetricRequest*, std::size_t,
                       MetricResult*);
QueryStatus QueryCambricon(const Device&, const MetricRequest*, std::size_t,
                           MetricResult*);
}  // namespace infini::rt::telemetry::detail
#endif
