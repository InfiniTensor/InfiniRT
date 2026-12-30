#include <cuda_runtime_api.h>
#include <infini/rt.h>
#include <infini/rt/telemetry.h>

#include <cstring>
#include <iostream>
#include <iterator>

#include "test_helper.h"

namespace {

using namespace infini::rt;
using namespace infini::rt::telemetry;

constexpr int kSkip = 77;

bool CheckDevice(test::TestContext& test, int index, int current) {
  const auto backend = runtime_device_type();
  const MetricRequest requests[] = {
      {MetricId::kPciBusId},   {MetricId::kMemoryTotal},
      {MetricId::kMemoryFree}, {MetricId::kMemoryUsedRatio},
      {MetricId::kMemoryFree}, {MetricId::kComputeUtilizationRatio}};
  MetricResult results[std::size(requests)];
  const Device device{Device::Type::kNvidia, index};
  const auto status = Query(device, requests, std::size(requests), results);
  int after = -1;
  test.Expect(runtime_device_type() == backend &&
                  cudaGetDevice(&after) == cudaSuccess && after == current,
              "Query changed the current Runtime backend or CUDA device.");
  if (!test.Expect(status == QueryStatus::kSuccess, "NVIDIA query failed."))
    return false;
  if (results[0].status == MetricStatus::kLibraryUnavailable ||
      results[0].status == MetricStatus::kDeviceUnmappable) {
    for (const auto& result : results)
      test.Expect(
          result.status == results[0].status && result.type == ValueType::kNone,
          "Unavailable devices must not expose readings.");
    std::cout << "Device " << index << " unavailable, metric status "
              << static_cast<int>(results[0].status) << '\n';
    return false;
  }
  char bus[32]{};
  test.Expect(cudaDeviceGetPCIBusId(bus, sizeof(bus), index) == cudaSuccess &&
                  results[0].type == ValueType::kString &&
                  std::strcmp(results[0].string_value, bus) == 0,
              "The PCI address must belong to the CUDA-visible ordinal.");
  test.Expect(results[1].type == ValueType::kUint64 &&
                  results[1].uint64_value > 0 &&
                  results[2].type == ValueType::kUint64 &&
                  results[2].uint64_value <= results[1].uint64_value &&
                  results[3].type == ValueType::kDouble &&
                  results[3].double_value >= 0 && results[3].double_value <= 1,
              "Invalid memory observations.");
  test.Expect(
      results[2].uint64_value == results[4].uint64_value &&
          results[2].observation_time_ns == results[4].observation_time_ns,
      "Duplicate metrics must share a sample.");
  if (results[5].status == MetricStatus::kSuccess)
    test.Expect(results[5].type == ValueType::kDouble &&
                    results[5].double_value >= 0 &&
                    results[5].double_value <= 1,
                "Utilization must be a fraction.");
  return true;
}

}  // namespace

int main() {
  test::TestContext test;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return kSkip;
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess) return 1;
  const auto previous = runtime_device_type();
  bool observed = false;
  for (int i = 0; i < count; ++i) {
    set_runtime_device_type(Device::Type::kNvidia);
    observed |= CheckDevice(test, i, current);
#ifdef WITH_CPU
    set_runtime_device_type(Device::Type::kCpu);
    observed |= CheckDevice(test, i, current);
#endif
  }
  set_runtime_device_type(previous);
  if (test.ExitCode() != 0) return test.ExitCode();
  return observed ? 0 : kSkip;
}
