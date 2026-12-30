#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <nvml.h>

#include <cstdio>
#include <cstring>
#include <type_traits>

#include "batch.h"
#include "telemetry_backend.h"

namespace infini::rt::telemetry::detail {

namespace {

MetricStatus Status(nvmlReturn_t result) {
  switch (result) {
    case NVML_SUCCESS:
      return MetricStatus::kSuccess;
    case NVML_ERROR_NOT_SUPPORTED:
    case NVML_ERROR_FUNCTION_NOT_FOUND:
      return MetricStatus::kNotSupported;
    case NVML_ERROR_NO_PERMISSION:
      return MetricStatus::kPermissionDenied;
    case NVML_ERROR_LIBRARY_NOT_FOUND:
      return MetricStatus::kLibraryUnavailable;
    default:
      return MetricStatus::kQueryFailed;
  }
}

Observation Observe(nvmlReturn_t status) {
  return {Status(status), status == NVML_ERROR_FUNCTION_NOT_FOUND ? 0 : Now(),
          static_cast<std::int32_t>(status)};
}

// Check each declaration against the ABI of the symbol passed to `dlsym`.
// CMake compiles this translation unit before enabling the adapter.
struct Nvml {
  using Text = nvmlReturn_t (*)(nvmlDevice_t, char*, unsigned);

  using Scalar = nvmlReturn_t (*)(nvmlDevice_t, unsigned*);

  nvmlReturn_t (*init)() = nullptr;

  nvmlReturn_t (*handle)(const char*, nvmlDevice_t*) = nullptr;

  Text uuid = nullptr;

  nvmlReturn_t (*mig_mode)(nvmlDevice_t, unsigned*, unsigned*) = nullptr;

  nvmlReturn_t (*virtualization)(nvmlDevice_t,
                                 nvmlGpuVirtualizationMode_t*) = nullptr;

  Text name = nullptr;

  nvmlReturn_t (*memory)(nvmlDevice_t, nvmlMemory_t*) = nullptr;

  nvmlReturn_t (*utilization)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;

  nvmlReturn_t (*clock)(nvmlDevice_t, nvmlClockType_t, unsigned*) = nullptr;

  Scalar pcie_generation = nullptr;

  Scalar pcie_width = nullptr;

  nvmlReturn_t (*pcie_throughput)(nvmlDevice_t, nvmlPcieUtilCounter_t,
                                  unsigned*) = nullptr;

  Scalar power = nullptr;

  nvmlReturn_t (*temperature)(nvmlDevice_t, nvmlTemperatureSensors_t,
                              unsigned*) = nullptr;

  Scalar power_limit = nullptr;

  MetricStatus ready = MetricStatus::kLibraryUnavailable;

  std::int32_t init_error = 0;

  Nvml() {
    // The loader reference and NVML initialization live for the process
    // lifetime.
    void* library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library) return;
#define LOAD(member, symbol)                                          \
  static_assert(std::is_same_v<decltype(member), decltype(&symbol)>); \
  member = reinterpret_cast<decltype(member)>(dlsym(library, #symbol))
    LOAD(init, nvmlInit_v2);
    LOAD(handle, nvmlDeviceGetHandleByPciBusId_v2);
    LOAD(uuid, nvmlDeviceGetUUID);
    LOAD(mig_mode, nvmlDeviceGetMigMode);
    LOAD(virtualization, nvmlDeviceGetVirtualizationMode);
    LOAD(name, nvmlDeviceGetName);
    LOAD(memory, nvmlDeviceGetMemoryInfo);
    LOAD(utilization, nvmlDeviceGetUtilizationRates);
    LOAD(clock, nvmlDeviceGetClockInfo);
    LOAD(pcie_generation, nvmlDeviceGetCurrPcieLinkGeneration);
    LOAD(pcie_width, nvmlDeviceGetCurrPcieLinkWidth);
    LOAD(pcie_throughput, nvmlDeviceGetPcieThroughput);
    LOAD(power, nvmlDeviceGetPowerUsage);
    LOAD(temperature, nvmlDeviceGetTemperature);
    LOAD(power_limit, nvmlDeviceGetPowerManagementLimit);
#undef LOAD
    if (!init) return;
    if (!handle || !uuid || !mig_mode || !virtualization) {
      ready = MetricStatus::kDeviceUnmappable;
      return;
    }
    const auto result = init();
    init_error = static_cast<std::int32_t>(result);
    ready = Status(result);
  }
};

struct Mapping {
  nvmlDevice_t handle{};

  char bus[32]{};

  char uuid[128]{};

  std::uint64_t bus_time_ns{};

  std::uint64_t uuid_time_ns{};
};

// Resolve the CUDA-visible ordinal on each call. PCI identifies a candidate
// parent only. Confirm its scope and UUID before exposing any NVML readings.
Observation Map(const Nvml& nvml, int index, Mapping& mapping) {
  cudaDeviceProp properties{};
  auto error = cudaGetDeviceProperties(&properties, index);
  if (error == cudaSuccess)
    error = cudaDeviceGetPCIBusId(mapping.bus, sizeof(mapping.bus), index);
  if (error != cudaSuccess)
    return {MetricStatus::kQueryFailed, Now(), static_cast<int>(error)};
  mapping.bus_time_ns = Now();

  auto status = nvml.handle(mapping.bus, &mapping.handle);
  if (status != NVML_SUCCESS)
    return {MetricStatus::kDeviceUnmappable, Now(), static_cast<int>(status)};

  nvmlGpuVirtualizationMode_t mode{};
  status = nvml.virtualization(mapping.handle, &mode);
  if (status != NVML_SUCCESS ||
      (mode != NVML_GPU_VIRTUALIZATION_MODE_NONE &&
       mode != NVML_GPU_VIRTUALIZATION_MODE_PASSTHROUGH))
    return {MetricStatus::kDeviceUnmappable, Now(), static_cast<int>(status)};

  unsigned current = 0, pending = 0;
  status = nvml.mig_mode(mapping.handle, &current, &pending);
  // `NVML_ERROR_NOT_SUPPORTED` indicates a device without MIG support.
  if (status != NVML_ERROR_NOT_SUPPORTED &&
      (status != NVML_SUCCESS || current != 0))
    return {MetricStatus::kDeviceUnmappable, Now(), static_cast<int>(status)};

  status = nvml.uuid(mapping.handle, mapping.uuid, sizeof(mapping.uuid));
  if (status != NVML_SUCCESS)
    return {MetricStatus::kDeviceUnmappable, Now(), static_cast<int>(status)};
  mapping.uuid_time_ns = Now();
  const auto* b = reinterpret_cast<const unsigned char*>(properties.uuid.bytes);
  char expected[64];
  std::snprintf(expected, sizeof(expected),
                "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%"
                "02x%02x%02x",
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9],
                b[10], b[11], b[12], b[13], b[14], b[15]);
  if (std::strncmp(mapping.uuid, expected, sizeof(mapping.uuid)) != 0)
    return {MetricStatus::kDeviceUnmappable, Now()};
  return {MetricStatus::kSuccess, mapping.uuid_time_ns};
}

class NvidiaBatch final : public Batch {
 public:
  NvidiaBatch(const Nvml& nvml, const Mapping& mapping)
      : nvml_(nvml), mapping_(mapping), device_(mapping.handle) {}

 private:
  void LoadRaw(MetricId id) override {
    if (id == MetricId::kPciBusId) {
      String(id, {MetricStatus::kSuccess, mapping_.bus_time_ns}, mapping_.bus);
      return;
    }
    if (id == MetricId::kDeviceUuid) {
      String(id, {MetricStatus::kSuccess, mapping_.uuid_time_ns},
             mapping_.uuid);
      return;
    }
    if (id == MetricId::kDeviceName) {
      char text[128]{};
      const auto status = nvml_.name ? nvml_.name(device_, text, sizeof(text))
                                     : NVML_ERROR_FUNCTION_NOT_FOUND;
      text[sizeof(text) - 1] = 0;
      String(id, Observe(status), text);
      return;
    }
    if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
        id == MetricId::kMemoryUsedRatio) {
      nvmlMemory_t memory{};
      const auto status = nvml_.memory ? nvml_.memory(device_, &memory)
                                       : NVML_ERROR_FUNCTION_NOT_FOUND;
      Memory(Observe(status), memory.total, memory.free);
      return;
    }
    if (id == MetricId::kComputeUtilizationRatio ||
        id == MetricId::kMemoryUtilizationRatio) {
      nvmlUtilization_t utilization{};
      const auto status = nvml_.utilization
                              ? nvml_.utilization(device_, &utilization)
                              : NVML_ERROR_FUNCTION_NOT_FOUND;
      const auto sample = Observe(status);
      Percent(MetricId::kComputeUtilizationRatio, sample, utilization.gpu);
      Percent(MetricId::kMemoryUtilizationRatio, sample, utilization.memory);
      return;
    }
    if (id == MetricId::kPcieTxThroughput ||
        id == MetricId::kPcieRxThroughput) {
      unsigned kb_per_second = 0;
      const auto counter = id == MetricId::kPcieTxThroughput
                               ? NVML_PCIE_UTIL_TX_BYTES
                               : NVML_PCIE_UTIL_RX_BYTES;
      const auto status =
          nvml_.pcie_throughput
              ? nvml_.pcie_throughput(device_, counter, &kb_per_second)
              : NVML_ERROR_FUNCTION_NOT_FOUND;
      Uint(id, Observe(status), kb_per_second * 1000ULL, 20000000ULL);
      return;
    }
    unsigned int value = 0;
    nvmlReturn_t s = NVML_ERROR_FUNCTION_NOT_FOUND;
    switch (id) {
      case MetricId::kCoreClock:
      case MetricId::kMemoryClock:
        if (nvml_.clock)
          s = nvml_.clock(
              device_,
              id == MetricId::kCoreClock ? NVML_CLOCK_SM : NVML_CLOCK_MEM,
              &value);
        break;
      case MetricId::kPcieLinkGeneration:
        if (nvml_.pcie_generation) s = nvml_.pcie_generation(device_, &value);
        break;
      case MetricId::kPcieLinkWidth:
        if (nvml_.pcie_width) s = nvml_.pcie_width(device_, &value);
        break;
      case MetricId::kPowerUsage:
        if (nvml_.power) s = nvml_.power(device_, &value);
        break;
      case MetricId::kPowerLimit:
        if (nvml_.power_limit) s = nvml_.power_limit(device_, &value);
        break;
      case MetricId::kChipTemperature:
        if (nvml_.temperature)
          s = nvml_.temperature(device_, NVML_TEMPERATURE_GPU, &value);
        break;
      default:
        break;
    }
    if (id == MetricId::kPowerUsage || id == MetricId::kPowerLimit)
      Double(id, Observe(s), value / 1000.0);
    else
      Uint(id, Observe(s), value);
  }

  const Nvml& nvml_;

  const Mapping& mapping_;

  nvmlDevice_t device_;
};

}  // namespace

void QueryNvidia(const QueryContext& query) {
  const auto count = query.count;
  auto* results = query.results;
  static const Nvml nvml;
  if (nvml.ready != MetricStatus::kSuccess) {
    FailBatch(results, count, nvml.ready, nvml.init_error);
    return;
  }
  Mapping mapping;
  const auto outcome = Map(nvml, query.device.index(), mapping);
  if (outcome.status != MetricStatus::kSuccess) {
    FailBatch(results, count, outcome.status, outcome.error);
    return;
  }
  NvidiaBatch(nvml, mapping).Read(count, results);
}

}  // namespace infini::rt::telemetry::detail
