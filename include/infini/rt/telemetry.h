#ifndef INFINI_RT_TELEMETRY_H_
#define INFINI_RT_TELEMETRY_H_

#include <infini/rt/detail/device.h>

#include <cstddef>
#include <cstdint>

namespace infini::rt::telemetry {

// Values are per explicitly requested device. Names and UUIDs are strings;
// capacities are bytes; clocks are MHz; temperatures are degrees Celsius;
// powers are watts; throughput and link capacity are bytes/second; utilization
// and bandwidth ratios are doubles. PCIe TX/RX are device-relative. The link
// capacity is theoretical, after line encoding and before protocol overhead.
// See telemetry.md for per-backend semantics.
enum class MetricId : std::uint32_t {
  kDeviceName = 1,
  kDeviceUuid = 2,
  kPciBusId = 3,
  kMemoryTotal = 4,
  kMemoryFree = 5,
  kMemoryUsedRatio = 6,
  kCoreClock = 7,
  kMemoryClock = 8,
  kPcieTxThroughput = 9,
  kPcieRxThroughput = 10,
  kPowerUsage = 11,
  kChipTemperature = 12,
  kPowerLimit = 13,
  kPcieLinkGeneration = 14,
  kPcieLinkWidth = 15,
  kPcieLinkPayloadCapacity = 16,
  kPcieTxBandwidthRatio = 17,
  kPcieRxBandwidthRatio = 18,
  // Vendor-reported device or principal compute-engine utilization, 0–1.
  // The engine and sampling semantics are backend-specific; this is not
  // occupancy, achieved FLOPS, or a measure of remaining compute capacity.
  kComputeUtilizationRatio = 19,
  // Vendor-reported memory-access activity/resource utilization, 0–1.
  // Never use this for memory capacity consumption or inferred byte throughput.
  kMemoryUtilizationRatio = 20,
};
enum class QueryStatus : std::uint32_t {
  kSuccess = 0,
  kInvalidArgument = 1,
  kInvalidDevice = 2,
  kError = 3,
};
enum class MetricStatus : std::uint32_t {
  kSuccess = 0,
  kNotSupported = 1,
  kBackendNotEnabled = 2,
  kLibraryUnavailable = 3,
  kNotImplemented = 4,
  kPermissionDenied = 5,
  kQueryFailed = 6,
  kDeviceUnmappable = 7,
};
enum class ValueType : std::uint32_t {
  kNone = 0,
  kUint64 = 1,
  kDouble = 2,
  kString = 3
};

struct MetricRequest {
  MetricId id;
};
// Results correspond positionally to requests. Read a value field only when
// status is kSuccess and type selects that field; zero can be a valid value.
struct MetricResult {
  MetricId id{};
  MetricStatus status{MetricStatus::kQueryFailed};
  ValueType type{ValueType::kNone};
  std::uint64_t uint64_value{};
  double double_value{};
  char string_value[128]{};
  // UTC Unix nanoseconds, recorded by software after the underlying call.
  // A zero value means unknown. Hardware sample and window are not inferred;
  // sampling_window_ns may be set when the vendor documents the window.
  std::uint64_t observation_time_ns{};
  std::uint64_t hardware_sample_time_ns{};
  std::uint64_t sampling_window_ns{};
  // Raw backend error when available, zero otherwise.
  std::int32_t backend_error{};
};

// Queries the explicit device without changing the calling thread's current
// device or synchronizing it. For count > 0, requests and results must point
// to non-overlapping arrays of at least count elements. For count == 0 either
// may be null. If results is non-null and requests is null, count result
// elements are initialized before kInvalidArgument is returned.
//
// QueryStatus reports argument, device or overall dispatch errors. kSuccess
// means request processing completed, not that all metrics succeeded. Results
// are initialized before device/dispatch errors, and each requested metric has
// its own status. Unknown IDs are reported as kNotSupported. A backend without
// an adapter may be unable to validate a nonnegative device index.
//
// Concurrent calls with independent arrays are supported; device mapping and
// vendor calls may be serialized. A batch is not an atomic hardware snapshot.
// Values and observation timestamps may be shared when metrics use one SDK
// call. No sampling thread is created. Mapping caches assume device visibility
// and topology remain stable for the process lifetime.
QueryStatus Query(const Device& device, const MetricRequest* requests,
                  std::size_t count, MetricResult* results);

}  // namespace infini::rt::telemetry
#endif
