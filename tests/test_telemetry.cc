#include <infini/rt.h>
#include <infini/rt/telemetry.h>

#include "test_helper.h"

using namespace infini::rt;
using namespace infini::rt::telemetry;

int main() {
  test::TestContext t;
  const auto original_backend = runtime_device_type();
  constexpr MetricId ids[] = {MetricId::kDeviceName,
                              MetricId::kDeviceUuid,
                              MetricId::kPciBusId,
                              MetricId::kMemoryTotal,
                              MetricId::kMemoryFree,
                              MetricId::kMemoryUsedRatio,
                              MetricId::kCoreClock,
                              MetricId::kMemoryClock,
                              MetricId::kPcieTxThroughput,
                              MetricId::kPcieRxThroughput,
                              MetricId::kPowerUsage,
                              MetricId::kChipTemperature,
                              MetricId::kPowerLimit,
                              MetricId::kPcieLinkGeneration,
                              MetricId::kPcieLinkWidth,
                              MetricId::kPcieLinkPayloadCapacity,
                              MetricId::kPcieTxBandwidthRatio,
                              MetricId::kPcieRxBandwidthRatio,
                              MetricId::kComputeUtilizationRatio,
                              MetricId::kMemoryUtilizationRatio};
  for (std::size_t i = 0; i < sizeof(ids) / sizeof(ids[0]); ++i)
    t.Expect(static_cast<std::uint32_t>(ids[i]) == i + 1,
             "Metric IDs must be contiguous.");
  Device cpu{Device::Type::kCpu};
  MetricRequest requests[] = {{MetricId::kDeviceName},
                              {static_cast<MetricId>(999)}};
  MetricResult results[2];
  t.Expect(Query(cpu, nullptr, 0, nullptr) == QueryStatus::kSuccess,
           "An empty query must succeed.");
  t.Expect(Query(cpu, nullptr, 1, results) == QueryStatus::kInvalidArgument,
           "A nonempty query requires a request array.");
  t.Expect(results[0].type == ValueType::kNone &&
               results[0].status == MetricStatus::kQueryFailed,
           "A null request must still initialize the output.");
  t.Expect(Query(cpu, requests, 1, nullptr) == QueryStatus::kInvalidArgument,
           "A nonempty query requires an output array.");
  t.Expect(Query(Device{Device::Type::kCpu, -1}, requests, 2, results) ==
               QueryStatus::kInvalidDevice,
           "Negative device indices must be rejected.");
  t.Expect(results[0].id == MetricId::kDeviceName &&
               results[0].type == ValueType::kNone,
           "Invalid devices must still initialize the output.");
  t.Expect(Query(Device{static_cast<Device::Type>(999)}, requests, 2,
                 results) == QueryStatus::kInvalidDevice,
           "Unknown device types must be rejected.");
#ifdef INFINI_RT_TEST_WITH_CPU
  t.Expect(Query(cpu, requests, 2, results) == QueryStatus::kSuccess &&
               results[0].status == MetricStatus::kNotSupported,
           "CPU metrics must report `kNotSupported`.");
#endif
  t.Expect(results[1].status == MetricStatus::kNotSupported,
           "Unknown metrics must report `kNotSupported`.");
  const auto expected = DeviceEnabled<Device::Type::kKunlun>::value
                            ? MetricStatus::kNotImplemented
                            : MetricStatus::kBackendNotEnabled;
  t.Expect(Query(Device{Device::Type::kKunlun}, requests, 2, results) ==
                   QueryStatus::kSuccess &&
               results[0].status == expected &&
               results[1].status == MetricStatus::kNotSupported,
           "Kunlun must follow the Runtime registry.");
  t.Expect(runtime_device_type() == original_backend,
           "Fallback queries must preserve the current backend.");
  return t.ExitCode();
}
