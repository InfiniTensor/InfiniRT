#include "vendor.h"

// clang-format off
#include <cuda_runtime_api.h>
#if __has_include(<ixml.h>)
#include <ixml.h>
#else
#include <api.h>
#endif
// clang-format on

#include <cstdio>
#include <cstring>
#include <mutex>

namespace infini::rt::telemetry::detail {

namespace {

MetricStatus Status(ixmlReturn_t rc) {
  if (rc == IXML_SUCCESS) return MetricStatus::kSuccess;
  if (rc == IXML_ERROR_NOT_SUPPORTED || rc == IXML_ERROR_FUNCTION_NOT_FOUND)
    return MetricStatus::kNotSupported;
  if (rc == IXML_ERROR_NO_PERMISSION) return MetricStatus::kPermissionDenied;
  if (rc == IXML_ERROR_LIBRARY_NOT_FOUND)
    return MetricStatus::kLibraryUnavailable;
  return MetricStatus::kQueryFailed;
}

struct Mapping {
  MetricStatus status{MetricStatus::kDeviceUnmappable};

  ixmlDevice_t device{};

  int error{};

  char bus[32]{};

  std::uint64_t bus_time{};
};

struct Ixml {
  void* so{};

  MetricStatus status{MetricStatus::kLibraryUnavailable};

  int error{};

  decltype(&ixmlInit_v2) init{};

  decltype(&ixmlDeviceGetHandleByPciBusId_v2) by_bus{};

  decltype(&ixmlDeviceGetUUID) uuid{};

  decltype(&ixmlDeviceGetName) name{};

  decltype(&ixmlDeviceGetMemoryInfo) memory{};

  decltype(&ixmlDeviceGetPowerUsage) power{};

  decltype(&ixmlDeviceGetTemperature) temperature{};

  decltype(&ixmlDeviceGetClockInfo) clock{};

  decltype(&ixmlDeviceGetCurrPcieLinkGeneration) generation{};

  decltype(&ixmlDeviceGetCurrPcieLinkWidth) width{};

#ifdef INFINI_RT_IXML_HAS_UTILIZATION
  decltype(&ixmlDeviceGetUtilizationRates) utilization{};
#endif

#ifdef INFINI_RT_IXML_HAS_PCIE_THROUGHPUT
  decltype(&ixmlDeviceGetPcieThroughput) throughput{};
#endif

  std::mutex mutex;

  Ixml() {
    so = dlopen("libixml.so", RTLD_NOW | RTLD_LOCAL);
    if (!so) return;
#define LOAD(x, n) x = Symbol<decltype(x)>(so, n)
    LOAD(init, "ixmlInit_v2");
    LOAD(by_bus, "ixmlDeviceGetHandleByPciBusId_v2");
    LOAD(uuid, "ixmlDeviceGetUUID");
    LOAD(name, "ixmlDeviceGetName");
    LOAD(memory, "ixmlDeviceGetMemoryInfo");
    LOAD(power, "ixmlDeviceGetPowerUsage");
    LOAD(temperature, "ixmlDeviceGetTemperature");
    LOAD(clock, "ixmlDeviceGetClockInfo");
    LOAD(generation, "ixmlDeviceGetCurrPcieLinkGeneration");
    LOAD(width, "ixmlDeviceGetCurrPcieLinkWidth");
#ifdef INFINI_RT_IXML_HAS_UTILIZATION
    LOAD(utilization, "ixmlDeviceGetUtilizationRates");
#endif
#ifdef INFINI_RT_IXML_HAS_PCIE_THROUGHPUT
    LOAD(throughput, "ixmlDeviceGetPcieThroughput");
#endif
#undef LOAD
    if (!init) return;
    auto rc = init();
    error = static_cast<int>(rc);
    status = Status(rc);
  }
};

Ixml& Library() {
  static Ixml* lib = new Ixml;
  return *lib;
}

Mapping Map(Ixml& lib, int ordinal) {
  Mapping map;
  if (!lib.by_bus || !lib.uuid) return map;
  cudaDeviceProp properties{};
  auto cuda = cudaGetDeviceProperties(&properties, ordinal);
  if (cuda == cudaSuccess)
    cuda = cudaDeviceGetPCIBusId(map.bus, sizeof(map.bus), ordinal);
  if (cuda != cudaSuccess) {
    map.error = static_cast<int>(cuda);
    return map;
  }
  map.bus_time = Now();
  auto rc = lib.by_bus(map.bus, &map.device);
  if (rc != IXML_SUCCESS) {
    map.status = Status(rc);
    map.error = static_cast<int>(rc);
    return map;
  }
  char actual[128]{};
  rc = lib.uuid(map.device, actual, sizeof(actual));
  if (rc != IXML_SUCCESS) {
    map.status = Status(rc);
    map.error = static_cast<int>(rc);
    return map;
  }
  const auto* b = reinterpret_cast<const unsigned char*>(properties.uuid.bytes);
  char expected[64]{};
  std::snprintf(expected, sizeof(expected),
                "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%"
                "02x%02x%02x",
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9],
                b[10], b[11], b[12], b[13], b[14], b[15]);
  if (std::strncmp(actual, expected, sizeof(actual)) != 0) return map;
  map.status = MetricStatus::kSuccess;
  return map;
}

}  // namespace

void QueryIluvatar(const QueryContext& query) {
  const auto& device = query.device;
  auto& lib = Library();
  std::lock_guard<std::mutex> lock(lib.mutex);
  if (lib.status != MetricStatus::kSuccess) {
    FailBatch(query.results, query.count, lib.status, lib.error);
    return;
  }
  auto map = Map(lib, device.index());
  if (map.status != MetricStatus::kSuccess) {
    FailBatch(query.results, query.count, map.status, map.error);
    return;
  }
#ifdef INFINI_RT_IXML_HAS_UTILIZATION
  bool utilization_done = false;
  ixmlUtilization_t utilization{};
  ixmlReturn_t utilization_status = IXML_ERROR_FUNCTION_NOT_FOUND;
  std::uint64_t utilization_time = 0;
#endif
  bool memory_done = false;
  ixmlMemory_t memory{};
  ixmlReturn_t memory_status = IXML_ERROR_FUNCTION_NOT_FOUND;
  std::uint64_t memory_time = 0;
  ReadBatch(query, [&](MetricId id, MetricResult& out) {
    if (id == MetricId::kPcieTxThroughput ||
        id == MetricId::kPcieRxThroughput) {
#ifdef INFINI_RT_IXML_HAS_PCIE_THROUGHPUT
      if (lib.throughput) {
        unsigned value = 0;
        const auto counter = id == MetricId::kPcieTxThroughput
                                 ? IXML_PCIE_UTIL_TX_BYTES
                                 : IXML_PCIE_UTIL_RX_BYTES;
        const auto rc = lib.throughput(map.device, counter, &value);
        SetThroughput(out, Status(rc), static_cast<int>(rc), value);
      }
#endif
      return;
    }
    auto rc = IXML_ERROR_FUNCTION_NOT_FOUND;
    unsigned value = 0;
    char text[128]{};
    if (id == MetricId::kPciBusId) {
      std::snprintf(text, sizeof(text), "%s", map.bus);
      rc = IXML_SUCCESS;
    } else if (id == MetricId::kDeviceName)
      rc = lib.name ? lib.name(map.device, text, sizeof(text)) : rc;
    else if (id == MetricId::kDeviceUuid)
      rc = lib.uuid ? lib.uuid(map.device, text, sizeof(text)) : rc;
    else if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree) {
      if (!memory_done) {
        memory_done = true;
        if (lib.memory) memory_status = lib.memory(map.device, &memory);
        memory_time = Now();
      }
      rc = memory_status;
    } else if (id == MetricId::kPowerUsage)
      rc = lib.power ? lib.power(map.device, &value) : rc;
    else if (id == MetricId::kComputeUtilizationRatio ||
             id == MetricId::kMemoryUtilizationRatio) {
#ifdef INFINI_RT_IXML_HAS_UTILIZATION
      if (!utilization_done) {
        utilization_done = true;
        if (lib.utilization)
          utilization_status = lib.utilization(map.device, &utilization);
        utilization_time = Now();
      }
      rc = utilization_status;
      value = id == MetricId::kComputeUtilizationRatio ? utilization.gpu
                                                       : utilization.memory;
#endif
    } else if (id == MetricId::kChipTemperature)
      rc = lib.temperature
               ? lib.temperature(map.device, IXML_TEMPERATURE_GPU, &value)
               : rc;
    else if (id == MetricId::kCoreClock || id == MetricId::kMemoryClock)
      rc = lib.clock ? lib.clock(map.device,
                                 id == MetricId::kCoreClock ? IXML_CLOCK_SM
                                                            : IXML_CLOCK_MEM,
                                 &value)
                     : rc;
    else if (id == MetricId::kPcieLinkGeneration && lib.generation)
      rc = lib.generation(map.device, &value);
    else if (id == MetricId::kPcieLinkWidth && lib.width)
      rc = lib.width(map.device, &value);
    out.status = Status(rc);
    out.backend_error = static_cast<int>(rc);
    out.observation_time_ns = Now();
#ifdef INFINI_RT_IXML_HAS_UTILIZATION
    if (id == MetricId::kComputeUtilizationRatio ||
        id == MetricId::kMemoryUtilizationRatio)
      out.observation_time_ns = utilization_time;
#endif
    if (id == MetricId::kPciBusId) out.observation_time_ns = map.bus_time;
    if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree)
      out.observation_time_ns = memory_time;
    if (rc == IXML_SUCCESS) {
      if ((id == MetricId::kComputeUtilizationRatio ||
           id == MetricId::kMemoryUtilizationRatio) &&
          !ValidPercent(value)) {
        out.status = MetricStatus::kQueryFailed;
        return;
      }
      if (((id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree) &&
           (memory.total == 0 || memory.free > memory.total)) ||
          (id == MetricId::kPcieLinkGeneration && value == 0) ||
          (id == MetricId::kPcieLinkWidth && (value == 0 || value > 32))) {
        out.status = MetricStatus::kQueryFailed;
        return;
      }
      if (id == MetricId::kDeviceName || id == MetricId::kDeviceUuid ||
          id == MetricId::kPciBusId) {
        out.type = ValueType::kString;
        text[sizeof(text) - 1] = 0;
        std::snprintf(out.string_value, sizeof(out.string_value), "%s", text);
      } else if (id == MetricId::kPowerUsage ||
                 id == MetricId::kComputeUtilizationRatio ||
                 id == MetricId::kMemoryUtilizationRatio) {
        out.type = ValueType::kDouble;
        out.double_value =
            id == MetricId::kPowerUsage ? value / 1000.0 : PercentRatio(value);
      } else {
        out.type = ValueType::kUint64;
        out.uint64_value = id == MetricId::kMemoryTotal  ? memory.total
                           : id == MetricId::kMemoryFree ? memory.free
                                                         : value;
      }
    }
  });
}

}  // namespace infini::rt::telemetry::detail
