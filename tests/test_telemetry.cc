#include <infini/rt/telemetry.h>

#include "test_helper.h"
using namespace infini::rt;
using namespace infini::rt::telemetry;
int main() {
  test::TestContext t;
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
             "contiguous metric IDs");
  Device cpu{Device::Type::kCpu};
  MetricRequest requests[] = {{MetricId::kDeviceName},
                              {static_cast<MetricId>(999)}};
  MetricResult results[2];
  t.Expect(Query(cpu, nullptr, 0, nullptr) == QueryStatus::kSuccess,
           "empty query");
  t.Expect(Query(cpu, nullptr, 1, results) == QueryStatus::kInvalidArgument,
           "null request");
  t.Expect(results[0].type == ValueType::kNone &&
               results[0].status == MetricStatus::kQueryFailed,
           "initialized on null request");
  t.Expect(Query(cpu, requests, 1, nullptr) == QueryStatus::kInvalidArgument,
           "null output");
  t.Expect(Query(Device{Device::Type::kCpu, -1}, requests, 2, results) ==
               QueryStatus::kInvalidDevice,
           "invalid device");
  t.Expect(results[0].id == MetricId::kDeviceName &&
               results[0].type == ValueType::kNone,
           "initialized on invalid device");
  t.Expect(Query(Device{static_cast<Device::Type>(999)}, requests, 2,
                 results) == QueryStatus::kInvalidDevice,
           "invalid type");
#ifdef INFINI_RT_TEST_WITH_CPU
  t.Expect(Query(cpu, requests, 2, results) == QueryStatus::kSuccess &&
               results[0].status == MetricStatus::kNotSupported,
           "CPU unsupported");
#endif
  t.Expect(results[1].status == MetricStatus::kNotSupported, "unknown metric");
  return t.ExitCode();
}
