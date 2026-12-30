#include <infini/rt/telemetry.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string_view>
#include <thread>
#include <vector>

#include "cuda_runtime_api.h"
#include "nvml.h"
#include "test_helper.h"

namespace {

using namespace infini::rt;
using namespace infini::rt::telemetry;

std::string_view scenario;
int cards[] = {0, 1};
bool reverse_order = false;
bool mig_enabled = false;
bool virtual_gpu = false;
bool wrong_uuid = false;
bool invalid_sample = false;
std::atomic<int> memory_calls{0};
std::atomic<int> utilization_calls{0};

int PhysicalId(int index) { return reverse_order ? 1 - index : index; }

}  // namespace

int cudaGetDeviceProperties(cudaDeviceProp* properties, int index) {
  properties->uuid.bytes[15] = static_cast<char>(PhysicalId(index) + 1);
  return cudaSuccess;
}

int cudaDeviceGetPCIBusId(char* bus, int size, int index) {
  std::snprintf(bus, size, "0000:0%d:00.0", PhysicalId(index) + 1);
  return cudaSuccess;
}

nvmlReturn_t nvmlInit_v2() { return NVML_SUCCESS; }

nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char* bus,
                                              nvmlDevice_t* handle) {
  *handle = &cards[std::strcmp(bus, "0000:01:00.0") == 0 ? 0 : 1];
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t card, char* uuid, unsigned size) {
  std::snprintf(uuid, size, "GPU-00000000-0000-0000-0000-00000000000%d",
                wrong_uuid ? 3 : *card + 1);
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMigMode(nvmlDevice_t, unsigned* current, unsigned*) {
  *current = mig_enabled;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetVirtualizationMode(
    nvmlDevice_t, nvmlGpuVirtualizationMode_t* mode) {
  *mode = virtual_gpu ? NVML_GPU_VIRTUALIZATION_MODE_VGPU
                      : NVML_GPU_VIRTUALIZATION_MODE_NONE;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t card, nvmlMemory_t* memory) {
  ++memory_calls;
  memory->total = 1024;
  memory->free = invalid_sample ? 1025 : 256 * (*card + 1);
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t,
                                           nvmlUtilization_t* utilization) {
  ++utilization_calls;
  utilization->gpu = invalid_sample ? 101 : 80;
  utilization->memory = 0;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t, unsigned*) {
  return NVML_ERROR_NO_PERMISSION;
}

nvmlReturn_t nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t,
                                                 unsigned* value) {
  *value = 1;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t, unsigned* value) {
  *value = 4;
  return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetPcieThroughput(nvmlDevice_t,
                                         nvmlPcieUtilCounter_t counter,
                                         unsigned* value) {
  if (counter == NVML_PCIE_UTIL_RX_BYTES) return NVML_ERROR_NO_PERMISSION;
  *value = 250000;
  return NVML_SUCCESS;
}

void* MockOpen(const char*, int) {
  return scenario == "no-library" ? nullptr : cards;
}

void* MockSymbol(void*, const char* symbol) {
  const std::string_view name(symbol);
  if (scenario == "no-init" && name == "nvmlInit_v2") return nullptr;
  if (scenario == "no-uuid" && name == "nvmlDeviceGetUUID") return nullptr;
  if (scenario == "no-mig" && name == "nvmlDeviceGetMigMode") return nullptr;
#define EXPORT(fn) \
  if (name == #fn) return reinterpret_cast<void*>(&fn)
  EXPORT(nvmlInit_v2);
  EXPORT(nvmlDeviceGetHandleByPciBusId_v2);
  EXPORT(nvmlDeviceGetUUID);
  EXPORT(nvmlDeviceGetMigMode);
  EXPORT(nvmlDeviceGetVirtualizationMode);
  EXPORT(nvmlDeviceGetMemoryInfo);
  EXPORT(nvmlDeviceGetUtilizationRates);
  EXPORT(nvmlDeviceGetPowerUsage);
  EXPORT(nvmlDeviceGetCurrPcieLinkGeneration);
  EXPORT(nvmlDeviceGetCurrPcieLinkWidth);
  EXPORT(nvmlDeviceGetPcieThroughput);
#undef EXPORT
  return nullptr;
}

namespace {

bool CheckDevice(int index) {
  const MetricRequest requests[] = {{MetricId::kMemoryFree},
                                    {MetricId::kPciBusId}};
  MetricResult results[2];
  return Query(Device{Device::Type::kNvidia, index}, requests, 2, results) ==
             QueryStatus::kSuccess &&
         results[0].status == MetricStatus::kSuccess &&
         results[0].uint64_value == 256u * (PhysicalId(index) + 1) &&
         results[1].type == ValueType::kString &&
         std::strcmp(results[1].string_value,
                     PhysicalId(index) ? "0000:02:00.0" : "0000:01:00.0") == 0;
}

void CheckBatch(test::TestContext& test) {
  const MetricRequest requests[] = {{MetricId::kMemoryUsedRatio},
                                    {MetricId::kMemoryFree},
                                    {MetricId::kMemoryFree},
                                    {MetricId::kMemoryTotal},
                                    {MetricId::kComputeUtilizationRatio},
                                    {MetricId::kMemoryUtilizationRatio},
                                    {MetricId::kPowerUsage},
                                    {MetricId::kChipTemperature},
                                    {MetricId::kPcieTxBandwidthRatio},
                                    {MetricId::kPcieLinkPayloadCapacity},
                                    {MetricId::kPcieRxBandwidthRatio},
                                    {MetricId::kDeviceUuid}};
  MetricResult results[std::size(requests)];
  const Device device{Device::Type::kNvidia};
  auto query = [&] {
    test.Expect(Query(device, requests, std::size(requests), results) ==
                    QueryStatus::kSuccess,
                "Batch dispatch failed.");
  };
  query();
  test.Expect(memory_calls == 1 && utilization_calls == 1,
              "Grouped readings must be cached.");
  test.Expect(
      results[0].type == ValueType::kDouble &&
          results[0].double_value == 0.75 &&
          results[1].type == ValueType::kUint64 &&
          results[1].uint64_value == 256 && results[2].uint64_value == 256 &&
          results[3].uint64_value == 1024 &&
          results[0].observation_time_ns > 0 &&
          results[0].observation_time_ns == results[2].observation_time_ns,
      "Memory values and timestamps must agree.");
  test.Expect(results[4].double_value == 0.8 &&
                  results[5].type == ValueType::kDouble &&
                  results[5].double_value == 0,
              "Zero utilization is valid.");
  test.Expect(
      results[6].status == MetricStatus::kPermissionDenied &&
          results[6].type == ValueType::kNone &&
          results[7].status == MetricStatus::kNotSupported,
      "Permission errors and missing optional symbols must be independent.");
  test.Expect(results[8].double_value == 0.25 &&
                  results[8].sampling_window_ns == 20000000 &&
                  results[9].uint64_value == 1000000000 &&
                  results[10].status == MetricStatus::kPermissionDenied &&
                  results[10].backend_error == NVML_ERROR_NO_PERMISSION &&
                  results[10].type == ValueType::kNone,
              "Derived PCIe metrics must propagate failures.");
  test.Expect(results[11].type == ValueType::kString &&
                  std::strcmp(results[11].string_value,
                              "GPU-00000000-0000-0000-0000-000000000001") == 0,
              "Expected the verified device UUID.");
  invalid_sample = true;
  query();
  test.Expect(results[0].status == MetricStatus::kQueryFailed &&
                  results[1].type == ValueType::kNone &&
                  results[4].status == MetricStatus::kQueryFailed &&
                  results[5].status == MetricStatus::kSuccess,
              "Reject invalid samples individually.");
  invalid_sample = false;
}

}  // namespace

int main(int argc, char** argv) {
  test::TestContext test;
  if (argc > 1) scenario = argv[1];
  const MetricRequest requests[] = {{MetricId::kMemoryTotal},
                                    {static_cast<MetricId>(999)}};
  MetricResult results[2];
  auto check = [&](Device device, MetricStatus expected) {
    test.Expect(Query(device, requests, 2, results) == QueryStatus::kSuccess &&
                    results[0].status == expected &&
                    results[0].type == ValueType::kNone &&
                    results[1].status == MetricStatus::kNotSupported,
                "Unexpected fallback or unknown metric status.");
  };
  const Device gpu{Device::Type::kNvidia};
  check(Device{Device::Type::kKunlun}, MetricStatus::kNotImplemented);
  check(Device{Device::Type::kMoore}, MetricStatus::kBackendNotEnabled);
  if (!scenario.empty()) {
    check(gpu, (scenario == "no-mig" || scenario == "no-uuid")
                   ? MetricStatus::kDeviceUnmappable
                   : MetricStatus::kLibraryUnavailable);
    return test.ExitCode();
  }
  test.Expect(Query(Device{Device::Type::kNvidia, 2}, requests, 2, results) ==
                  QueryStatus::kInvalidDevice,
              "An out-of-range CUDA ordinal must be rejected.");
  CheckBatch(test);
  test.Expect(CheckDevice(0) && CheckDevice(1),
              "The initial device mapping failed.");
  reverse_order = true;
  test.Expect(CheckDevice(0) && CheckDevice(1),
              "The mapping must follow the visible device order.");
  const auto before = memory_calls.load();
  for (bool* condition : {&mig_enabled, &virtual_gpu, &wrong_uuid}) {
    *condition = true;
    check(gpu, MetricStatus::kDeviceUnmappable);
    *condition = false;
  }
  test.Expect(memory_calls == before,
              "Unverified parent data must never be read.");
  std::atomic<bool> passed{true};
  std::vector<std::thread> workers;
  for (int i = 0; i < 4; ++i) {
    workers.emplace_back([&, i] {
      for (int j = 0; j < 100; ++j) {
        if (!CheckDevice((i + j) % 2)) passed = false;
      }
    });
  }
  for (auto& worker : workers) worker.join();
  test.Expect(passed,
              "Concurrent queries must use independent device mappings.");
  return test.ExitCode();
}
