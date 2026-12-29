#include <infini/rt/telemetry.h>

#include "telemetry/capabilities.h"
#include "telemetry/telemetry_backend.h"
#ifdef WITH_NVIDIA
#include <cuda_runtime_api.h>
#endif

namespace infini::rt::telemetry {
namespace {
using detail::Known;
using detail::VendorCandidate;
bool Enabled(Device::Type type) {
  switch (type) {
#ifdef WITH_CPU
    case Device::Type::kCpu:
      return true;
#endif
#ifdef WITH_NVIDIA
    case Device::Type::kNvidia:
      return true;
#endif
#ifdef WITH_ASCEND
    case Device::Type::kAscend:
      return true;
#endif
#ifdef WITH_CAMBRICON
    case Device::Type::kCambricon:
      return true;
#endif
#ifdef WITH_METAX
    case Device::Type::kMetax:
      return true;
#endif
#ifdef WITH_MOORE
    case Device::Type::kMoore:
      return true;
#endif
#ifdef WITH_ILUVATAR
    case Device::Type::kIluvatar:
      return true;
#endif
#ifdef WITH_HYGON
    case Device::Type::kHygon:
      return true;
#endif
#ifdef WITH_THEAD
    case Device::Type::kThead:
      return true;
#endif
#ifdef WITH_MARS
    case Device::Type::kMars:
      return true;
#endif
    default:
      return false;
  }
}
}  // namespace

QueryStatus Query(const Device& device, const MetricRequest* requests,
                  std::size_t count, MetricResult* results) {
  if (count && (!requests || !results)) {
    if (results && !requests)
      for (std::size_t i = 0; i < count; ++i) results[i] = MetricResult{};
    return QueryStatus::kInvalidArgument;
  }
  for (std::size_t i = 0; i < count; ++i) {
    results[i] = MetricResult{};
    results[i].id = requests[i].id;
    if (!Known(requests[i].id)) results[i].status = MetricStatus::kNotSupported;
  }
  const auto type = static_cast<int>(device.type());
  if (type < 0 || type >= static_cast<int>(Device::Type::kCount) ||
      device.index() < 0 ||
      (device.type() == Device::Type::kCpu && device.index() != 0))
    return QueryStatus::kInvalidDevice;
  if (!count) return QueryStatus::kSuccess;
  if (!Enabled(device.type())) {
    for (std::size_t i = 0; i < count; ++i)
      if (Known(requests[i].id))
        results[i].status = MetricStatus::kBackendNotEnabled;
    return QueryStatus::kSuccess;
  }
  if (device.type() == Device::Type::kCpu) {
    for (std::size_t i = 0; i < count; ++i)
      if (Known(requests[i].id))
        results[i].status = MetricStatus::kNotSupported;
    return QueryStatus::kSuccess;
  }
#ifdef WITH_ASCEND
  if (device.type() == Device::Type::kAscend) {
    for (std::size_t i = 0; i < count; ++i) {
      if (!Known(requests[i].id)) continue;
      if (VendorCandidate(device.type(), requests[i].id)) {
#if defined(INFINI_RT_HAS_ASCEND_DCMI)
        results[i].status = MetricStatus::kQueryFailed;
#elif defined(INFINI_RT_HAS_ASCEND_DCMI_HEADER)
        results[i].status = MetricStatus::kNotImplemented;
#else
        results[i].status = MetricStatus::kLibraryUnavailable;
#endif
      } else
        results[i].status = MetricStatus::kNotImplemented;
    }
#ifdef INFINI_RT_HAS_ASCEND_DCMI
    return detail::QueryAscend(device, requests, count, results);
#else
    return QueryStatus::kSuccess;
#endif
  }
#endif
  if (device.type() == Device::Type::kCambricon) {
    for (std::size_t i = 0; i < count; ++i)
      if (Known(requests[i].id))
        results[i].status = MetricStatus::kNotImplemented;
#ifdef INFINI_RT_HAS_CNDEV
    return detail::QueryCambricon(device, requests, count, results);
#else
    for (std::size_t i = 0; i < count; ++i)
      if (VendorCandidate(device.type(), requests[i].id))
        results[i].status = MetricStatus::kLibraryUnavailable;
    return QueryStatus::kSuccess;
#endif
  }
  if (device.type() == Device::Type::kThead) {
    for (std::size_t i = 0; i < count; ++i)
      if (Known(requests[i].id))
        results[i].status = MetricStatus::kNotImplemented;
#ifdef INFINI_RT_HAS_THEAD_HGML
    return detail::QueryThead(device, requests, count, results);
#else
    for (std::size_t i = 0; i < count; ++i)
      if (VendorCandidate(device.type(), requests[i].id))
        results[i].status = MetricStatus::kLibraryUnavailable;
    return QueryStatus::kSuccess;
#endif
  }
  if (device.type() == Device::Type::kHygon) {
    for (std::size_t i = 0; i < count; ++i)
      if (Known(requests[i].id))
        results[i].status = MetricStatus::kNotImplemented;
#ifdef INFINI_RT_HAS_HYGON_RSMI
    return detail::QueryHygon(device, requests, count, results);
#else
    for (std::size_t i = 0; i < count; ++i)
      if (VendorCandidate(device.type(), requests[i].id))
        results[i].status = MetricStatus::kLibraryUnavailable;
    return QueryStatus::kSuccess;
#endif
  }
  if (device.type() == Device::Type::kMoore) {
    for (std::size_t i = 0; i < count; ++i)
      if (Known(requests[i].id))
        results[i].status = MetricStatus::kNotImplemented;
#ifdef INFINI_RT_HAS_MTML
    return detail::QueryMoore(device, requests, count, results);
#else
    for (std::size_t i = 0; i < count; ++i)
      if (VendorCandidate(device.type(), requests[i].id))
        results[i].status = MetricStatus::kLibraryUnavailable;
    return QueryStatus::kSuccess;
#endif
  }
  if (device.type() == Device::Type::kIluvatar) {
    for (std::size_t i = 0; i < count; ++i)
      if (Known(requests[i].id))
        results[i].status = MetricStatus::kNotImplemented;
#ifdef INFINI_RT_HAS_IXML
    return detail::QueryIluvatar(device, requests, count, results);
#else
    for (std::size_t i = 0; i < count; ++i)
      if (VendorCandidate(device.type(), requests[i].id))
        results[i].status = MetricStatus::kLibraryUnavailable;
    return QueryStatus::kSuccess;
#endif
  }
  if (device.type() == Device::Type::kMetax) {
    for (std::size_t i = 0; i < count; ++i)
      if (Known(requests[i].id))
        results[i].status = MetricStatus::kNotImplemented;
#ifdef INFINI_RT_HAS_MXSML
    return detail::QueryMetax(device, requests, count, results);
#else
    for (std::size_t i = 0; i < count; ++i)
      if (VendorCandidate(device.type(), requests[i].id))
        results[i].status = MetricStatus::kLibraryUnavailable;
    return QueryStatus::kSuccess;
#endif
  }
  if (device.type() == Device::Type::kNvidia) {
#ifdef WITH_NVIDIA
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess)
      return QueryStatus::kError;
    if (device.index() >= device_count) return QueryStatus::kInvalidDevice;
#endif
#ifdef INFINI_RT_HAS_NVML
    return detail::QueryNvidia(device, requests, count, results);
#else
    for (std::size_t i = 0; i < count; ++i)
      if (Known(requests[i].id))
        results[i].status = MetricStatus::kLibraryUnavailable;
    return QueryStatus::kSuccess;
#endif
  }
  for (std::size_t i = 0; i < count; ++i)
    if (Known(requests[i].id))
      results[i].status = MetricStatus::kNotImplemented;
  return QueryStatus::kSuccess;
}
}  // namespace infini::rt::telemetry
