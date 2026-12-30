#ifndef INFINI_RT_TELEMETRY_H_
#define INFINI_RT_TELEMETRY_H_

#include <infini/rt/detail/device.h>

#include <cstddef>
#include <cstdint>

namespace infini::rt::telemetry {

// Each metric describes the requested device. Capacities use bytes, clocks
// use MHz, temperature uses degrees Celsius and power uses watts. Throughput
// and link capacity use bytes per second. PCIe directions are device-relative.
// Link capacity accounts for line encoding and excludes protocol overhead.
// See `docs/api/telemetry.md` for vendor-specific measurements.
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

// Results follow request order. When `status` is `MetricStatus::kSuccess`,
// read the field indicated by `type`. Zero is a valid measurement.
struct MetricResult {
  MetricId id{};

  MetricStatus status{MetricStatus::kQueryFailed};

  ValueType type{ValueType::kNone};

  std::uint64_t uint64_value{};

  double double_value{};

  char string_value[128]{};

  // Software records the observation time in nanoseconds since the Unix epoch.
  // Zero indicates an unknown timestamp or sampling window.
  std::uint64_t observation_time_ns{};

  std::uint64_t hardware_sample_time_ns{};

  std::uint64_t sampling_window_ns{};

  // The raw backend error is zero when unavailable.
  std::int32_t backend_error{};
};

struct QueryOptions {
  // Only set this for a deployment known to expose whole physical devices.
  // Required for Ascend, Hygon and Iluvatar, and for Cambricon when
  // CNDev cannot check both MIM and sMLU modes.
  // This never overrides a failed identity check or a detected partition.
  bool whole_device_confirmed = false;
};

// Query a Runtime-visible logical device without changing the current device
// or synchronizing it. An unverified mapping or a detected partition yields
// `kDeviceUnmappable` for metrics that require a whole device.
//
// For a nonzero `count`, supply non-overlapping `requests` and `results` arrays
// with at least `count` elements each. Either pointer may be null for an empty
// query. A valid output array is initialized even if validation fails.
//
// `QueryStatus::kSuccess` indicates that dispatch completed. Check each
// result's `status` before reading it. Unknown IDs return `kNotSupported`. A
// backend without an adapter may be unable to validate a nonnegative device
// index.
//
// Concurrent calls may use independent output arrays. Vendor calls may be
// serialized. Metrics in a batch can share samples and timestamps. The batch
// does not represent an atomic hardware snapshot.
QueryStatus Query(const Device& device, const MetricRequest* requests,
                  std::size_t count, MetricResult* results);

// Supply per-call scope information for SDKs without partition detection.
QueryStatus QueryWithOptions(const Device& device,
                             const MetricRequest* requests, std::size_t count,
                             MetricResult* results, QueryOptions options);

}  // namespace infini::rt::telemetry

#endif
