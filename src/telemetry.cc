#include <infini/rt.h>
#include <infini/rt/telemetry.h>

#include "telemetry/capabilities.h"
#include "telemetry/common.h"
#include "telemetry/telemetry_backend.h"

namespace infini::rt::telemetry {

namespace {

template <Device::Type... types>
bool Enabled(Device::Type type, List<types...>) {
  return ((type == types && DeviceEnabled<types>::value) || ...);
}

using Adapter = void (*)(const detail::QueryContext&);

Adapter LookupAdapter(Device::Type type) {
  switch (type) {
#ifdef INFINI_RT_HAS_NVML
    case Device::Type::kNvidia:
      return detail::QueryNvidia;
#endif
#ifdef INFINI_RT_HAS_CNDEV
    case Device::Type::kCambricon:
      return detail::QueryCambricon;
#endif
#ifdef INFINI_RT_HAS_ASCEND_DCMI
    case Device::Type::kAscend:
      return detail::QueryAscend;
#endif
#ifdef INFINI_RT_HAS_MXSML
    case Device::Type::kMetax:
      return detail::QueryMetax;
#endif
#ifdef INFINI_RT_HAS_MTML
    case Device::Type::kMoore:
      return detail::QueryMoore;
#endif
#ifdef INFINI_RT_HAS_IXML
    case Device::Type::kIluvatar:
      return detail::QueryIluvatar;
#endif
#ifdef INFINI_RT_HAS_HYGON_RSMI
    case Device::Type::kHygon:
      return detail::QueryHygon;
#endif
    default:
      return nullptr;
  }
}

}  // namespace

QueryStatus Query(const Device& device, const MetricRequest* requests,
                  std::size_t count, MetricResult* results) {
  return QueryWithOptions(device, requests, count, results, {});
}

QueryStatus QueryWithOptions(const Device& device,
                             const MetricRequest* requests, std::size_t count,
                             MetricResult* results, QueryOptions options) {
  if (count && !results) return QueryStatus::kInvalidArgument;
  for (std::size_t i = 0; i < count; ++i) {
    results[i] = MetricResult{};
    if (!requests) continue;
    results[i].id = requests[i].id;
    if (!detail::Known(requests[i].id)) {
      results[i].status = MetricStatus::kNotSupported;
    }
  }
  if (count && !requests) return QueryStatus::kInvalidArgument;
  const auto type = device.type();
  if (static_cast<int>(type) < 0 || type >= Device::Type::kCount ||
      device.index() < 0 || (type == Device::Type::kCpu && device.index() != 0))
    return QueryStatus::kInvalidDevice;
  if (!count) return QueryStatus::kSuccess;

  if (!Enabled(type, AllDeviceTypes{})) {
    detail::FailBatch(results, count, MetricStatus::kBackendNotEnabled);
  } else if (type == Device::Type::kCpu) {
    detail::FailBatch(results, count, MetricStatus::kNotSupported);
  } else {
    bool wanted = false;
    for (std::size_t i = 0; i < count; ++i) {
      if (!detail::Known(results[i].id)) continue;
      if (detail::VendorCandidate(type, results[i].id))
        wanted = true;
      else
        results[i].status = MetricStatus::kNotImplemented;
    }
    if (!wanted && type != Device::Type::kNvidia) return QueryStatus::kSuccess;
    int devices = 0;
    if (runtime::GetDeviceCount(type, &devices) != runtime::kSuccess)
      return QueryStatus::kError;
    if (device.index() >= devices) return QueryStatus::kInvalidDevice;
    if (!wanted) return QueryStatus::kSuccess;

    const auto adapter = LookupAdapter(type);
    if (!adapter) {
      detail::FailBatch(results, count, MetricStatus::kLibraryUnavailable);
    } else if (!options.whole_device_confirmed &&
               (type == Device::Type::kAscend ||
                type == Device::Type::kIluvatar ||
                type == Device::Type::kHygon)) {
      detail::FailBatch(results, count, MetricStatus::kDeviceUnmappable);
    } else {
      adapter({device, devices, count, results, options});
    }
  }
  return QueryStatus::kSuccess;
}

}  // namespace infini::rt::telemetry
