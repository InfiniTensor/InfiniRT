#include "capabilities.h"
#include "common.h"
#include "pcie_capacity.h"
#include "telemetry_backend.h"
// clang-format off
#include <cuda_runtime_api.h>
#if __has_include(<ixml.h>)
#include <ixml.h>
#else
#include <api.h>
#endif
// clang-format on
#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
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
  std::shared_ptr<std::mutex> query_mutex;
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
  std::map<int, Mapping> devices;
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
  std::lock_guard<std::mutex> lock(lib.mutex);
  auto it = lib.devices.find(ordinal);
  if (it != lib.devices.end()) return it->second;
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
  if (std::strcmp(actual, expected) != 0) return map;
  map.status = MetricStatus::kSuccess;
  map.query_mutex = std::make_shared<std::mutex>();
  lib.devices.emplace(ordinal, map);
  return map;
}
bool Supported(MetricId id) {
  return VendorCandidate(Device::Type::kIluvatar, id);
}

}  // namespace

QueryStatus QueryIluvatar(const Device& device, const MetricRequest* requests,
                          std::size_t count, MetricResult* results) {
  int total = 0;
  if (cudaGetDeviceCount(&total) != cudaSuccess) return QueryStatus::kError;
  if (device.index() >= total) return QueryStatus::kInvalidDevice;
#ifndef INFINI_RT_IXML_ASSUME_WHOLE
  // IXML's published binding does not expose a documented partition-mode
  // query. A shared device can report its parent's UUID. If the
  // whole-device assumption is disabled, refuse the mapping.
  for (std::size_t i = 0; i < count; ++i)
    if (Supported(requests[i].id))
      results[i].status = MetricStatus::kDeviceUnmappable;
  return QueryStatus::kSuccess;
#endif
  bool wanted = false;
  for (std::size_t i = 0; i < count; ++i) wanted |= Supported(requests[i].id);
  if (!wanted) return QueryStatus::kSuccess;
  auto& lib = Library();
  Mapping map;
  if (lib.status == MetricStatus::kSuccess)
    map = Map(lib, device.index());
  else {
    map.status = lib.status;
    map.error = lib.error;
  }
  if (map.status != MetricStatus::kSuccess) {
    for (std::size_t i = 0; i < count; ++i)
      if (Supported(requests[i].id)) {
        results[i].status = map.status;
        results[i].backend_error = map.error;
      }
    return QueryStatus::kSuccess;
  }
  // The binding does not establish same-handle concurrency guarantees for IXML.
  std::lock_guard<std::mutex> query_lock(*map.query_mutex);
  constexpr auto kCacheSize = kMetricCacheSize;
  std::array<MetricResult, kCacheSize> cache{};
  std::array<bool, kCacheSize> done{};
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
  bool gen_done = false, width_done = false;
  unsigned gen = 0, width = 0;
  ixmlReturn_t gen_status = IXML_ERROR_FUNCTION_NOT_FOUND,
               width_status = IXML_ERROR_FUNCTION_NOT_FOUND;
  std::uint64_t gen_time = 0, width_time = 0;
  bool traffic_done[2]{};
  unsigned traffic[2]{};
  ixmlReturn_t traffic_status[2] = {IXML_ERROR_FUNCTION_NOT_FOUND,
                                    IXML_ERROR_FUNCTION_NOT_FOUND};
  std::uint64_t traffic_time[2]{};
  for (std::size_t i = 0; i < count; ++i) {
    const auto id = requests[i].id;
    if (!Supported(id)) continue;
    const auto index = static_cast<unsigned>(id);
    if (index >= cache.size()) {
      results[i].status = MetricStatus::kNotSupported;
      continue;
    }
    auto& out = cache[index];
    if (id == MetricId::kPcieTxThroughput ||
        id == MetricId::kPcieRxThroughput ||
        id == MetricId::kPcieTxBandwidthRatio ||
        id == MetricId::kPcieRxBandwidthRatio) {
      if (!done[index]) {
        done[index] = true;
        out.id = id;
        const bool ratio = id == MetricId::kPcieTxBandwidthRatio ||
                           id == MetricId::kPcieRxBandwidthRatio;
        const int direction = id == MetricId::kPcieTxThroughput ||
                                      id == MetricId::kPcieTxBandwidthRatio
                                  ? 0
                                  : 1;
        if (!traffic_done[direction]) {
          traffic_done[direction] = true;
#ifdef INFINI_RT_IXML_HAS_PCIE_THROUGHPUT
          if (lib.throughput)
            traffic_status[direction] =
                lib.throughput(map.device,
                               direction == 0 ? IXML_PCIE_UTIL_TX_BYTES
                                              : IXML_PCIE_UTIL_RX_BYTES,
                               &traffic[direction]);
#endif
          traffic_time[direction] = Now();
        }
        auto rc = traffic_status[direction];
        out.observation_time_ns = traffic_time[direction];
        if (ratio && rc == IXML_SUCCESS) {
          if (!gen_done) {
            gen_done = true;
            if (lib.generation) gen_status = lib.generation(map.device, &gen);
            gen_time = Now();
          }
          if (!width_done) {
            width_done = true;
            if (lib.width) width_status = lib.width(map.device, &width);
            width_time = Now();
          }
          if (gen_status != IXML_SUCCESS)
            rc = gen_status;
          else if (width_status != IXML_SUCCESS)
            rc = width_status;
          if (gen_time > out.observation_time_ns)
            out.observation_time_ns = gen_time;
          if (width_time > out.observation_time_ns)
            out.observation_time_ns = width_time;
        }
        out.status = Status(rc);
        out.backend_error = static_cast<int>(rc);
        if (rc == IXML_SUCCESS) {
          // IXML specifies KB/s; interpret the SI prefix as 1000 B, not KiB.
          const auto bytes =
              static_cast<std::uint64_t>(traffic[direction]) * 1000ULL;
          if (!ratio) {
            out.type = ValueType::kUint64;
            out.uint64_value = bytes;
          } else {
            std::uint64_t capacity = 0;
            if (!PcieCapacity(gen, width, &capacity))
              out.status = MetricStatus::kNotSupported;
            else {
              out.type = ValueType::kDouble;
              out.double_value = static_cast<double>(bytes) / capacity;
            }
          }
        }
      }
      results[i] = out;
      continue;
    }
    if (!done[index]) {
      done[index] = true;
      out.id = id;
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
      else if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
               id == MetricId::kMemoryUsedRatio) {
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
      else if (id == MetricId::kPcieLinkGeneration ||
               id == MetricId::kPcieLinkWidth ||
               id == MetricId::kPcieLinkPayloadCapacity) {
        if (id != MetricId::kPcieLinkWidth && !gen_done) {
          gen_done = true;
          if (lib.generation) gen_status = lib.generation(map.device, &gen);
          gen_time = Now();
        }
        if (id != MetricId::kPcieLinkGeneration && !width_done) {
          width_done = true;
          if (lib.width) width_status = lib.width(map.device, &width);
          width_time = Now();
        }
        rc = id == MetricId::kPcieLinkWidth ? width_status : gen_status;
        if (id == MetricId::kPcieLinkPayloadCapacity && rc == IXML_SUCCESS)
          rc = width_status;
        value = id == MetricId::kPcieLinkGeneration ? gen : width;
      }
      out.status = Status(rc);
      out.backend_error = static_cast<int>(rc);
      out.observation_time_ns = Now();
#ifdef INFINI_RT_IXML_HAS_UTILIZATION
      if (id == MetricId::kComputeUtilizationRatio ||
          id == MetricId::kMemoryUtilizationRatio)
        out.observation_time_ns = utilization_time;
#endif
      if (id == MetricId::kPciBusId) out.observation_time_ns = map.bus_time;
      if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
          id == MetricId::kMemoryUsedRatio)
        out.observation_time_ns = memory_time;
      if (id == MetricId::kPcieLinkGeneration)
        out.observation_time_ns = gen_time;
      if (id == MetricId::kPcieLinkWidth) out.observation_time_ns = width_time;
      if (id == MetricId::kPcieLinkPayloadCapacity)
        out.observation_time_ns = gen_time > width_time ? gen_time : width_time;
      if (rc == IXML_SUCCESS) {
        if ((id == MetricId::kComputeUtilizationRatio ||
             id == MetricId::kMemoryUtilizationRatio) &&
            !ValidPercent(value)) {
          out.status = MetricStatus::kQueryFailed;
          results[i] = out;
          continue;
        }
        if (((id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
              id == MetricId::kMemoryUsedRatio) &&
             (memory.total == 0 || memory.free > memory.total)) ||
            (id == MetricId::kPcieLinkGeneration && gen == 0) ||
            (id == MetricId::kPcieLinkWidth && (width == 0 || width > 32))) {
          out.status = MetricStatus::kQueryFailed;
          results[i] = out;
          continue;
        }
        if (id == MetricId::kDeviceName || id == MetricId::kDeviceUuid ||
            id == MetricId::kPciBusId) {
          out.type = ValueType::kString;
          std::snprintf(out.string_value, sizeof(out.string_value), "%s", text);
        } else if (id == MetricId::kMemoryUsedRatio) {
          if (memory.total == 0 || memory.free > memory.total)
            out.status = MetricStatus::kQueryFailed;
          else {
            out.type = ValueType::kDouble;
            out.double_value =
                double(memory.total - memory.free) / memory.total;
          }
        } else if (id == MetricId::kPcieLinkPayloadCapacity) {
          if (!PcieCapacity(gen, width, &out.uint64_value))
            out.status = MetricStatus::kNotSupported;
          else
            out.type = ValueType::kUint64;
        } else if (id == MetricId::kPowerUsage ||
                   id == MetricId::kComputeUtilizationRatio ||
                   id == MetricId::kMemoryUtilizationRatio) {
          out.type = ValueType::kDouble;
          out.double_value = id == MetricId::kPowerUsage ? value / 1000.0
                                                         : PercentRatio(value);
        } else {
          out.type = ValueType::kUint64;
          out.uint64_value = id == MetricId::kMemoryTotal  ? memory.total
                             : id == MetricId::kMemoryFree ? memory.free
                                                           : value;
        }
      }
    }
    results[i] = out;
  }
  return QueryStatus::kSuccess;
}
}  // namespace infini::rt::telemetry::detail
