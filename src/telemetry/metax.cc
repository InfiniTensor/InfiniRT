#include "capabilities.h"
#include "common.h"
#include "pcie_capacity.h"
#include "telemetry_backend.h"
// clang-format off
#include <mcr/mc_runtime.h>
#include <MxSml.h>
#include <MxSmlExtension.h>
// clang-format on
#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

namespace infini::rt::telemetry::detail {
namespace {
MetricStatus Status(mxSmlExReturn_t rc) {
  if (rc == MXSMLEX_SUCCESS) return MetricStatus::kSuccess;
  if (rc == MXSMLEX_ERROR_NOT_SUPPORTED ||
      rc == MXSMLEX_ERROR_FUNCTION_NOT_FOUND)
    return MetricStatus::kNotSupported;
  if (rc == MXSMLEX_ERROR_NO_PERMISSION) return MetricStatus::kPermissionDenied;
  if (rc == MXSMLEX_ERROR_LIBRARY_NOT_FOUND)
    return MetricStatus::kLibraryUnavailable;
  return MetricStatus::kQueryFailed;
}
struct Mapping {
  MetricStatus status{MetricStatus::kDeviceUnmappable};
  mxsmlExDevice_t device{};
  unsigned index{};
  int error{};
  char bus[32]{};
  std::uint64_t bus_time{};
  std::shared_ptr<std::mutex> query_mutex;
};
struct Mxsml {
  void* so{};
  MetricStatus status{MetricStatus::kLibraryUnavailable};
  int error{};
  decltype(&mxSmlInit) init{};
  decltype(&mxSmlGetDeviceCount) count{};
  decltype(&mxSmlGetDeviceInfo) info{};
  decltype(&mxSmlGetPcieInfo) pcie{};
  decltype(&mxSmlExInit) ex_init{};
  decltype(&mxSmlExDeviceGetHandleByUUID) by_uuid{};
  decltype(&mxSmlExDeviceGetUUID) uuid{};
  decltype(&mxSmlExDeviceGetName) name{};
  decltype(&mxSmlExDeviceGetMemoryInfo) memory{};
  decltype(&mxSmlExGetPowerUsage) power{};
  decltype(&mxSmlExDeviceGetTemperature) temperature{};
  decltype(&mxSmlExDeviceGetClockInfo) clock{};
#ifdef INFINI_RT_MXSML_HAS_UTILIZATION
  decltype(&mxSmlExDeviceGetUtilization) utilization{};
#endif
#ifdef INFINI_RT_MXSML_HAS_PCIE_THROUGHPUT
  decltype(&mxSmlExGetPcieThroughput) throughput{};
#endif
  std::mutex mutex;
  std::map<int, Mapping> devices;
  Mxsml() {
    so = dlopen("libmxsml.so", RTLD_NOW | RTLD_LOCAL);
    if (!so) return;
#define LOAD(x, n) x = Symbol<decltype(x)>(so, n)
    LOAD(init, "mxSmlInit");
    LOAD(count, "mxSmlGetDeviceCount");
    LOAD(info, "mxSmlGetDeviceInfo");
    LOAD(pcie, "mxSmlGetPcieInfo");
    LOAD(ex_init, "mxSmlExInit");
    LOAD(by_uuid, "mxSmlExDeviceGetHandleByUUID");
    LOAD(uuid, "mxSmlExDeviceGetUUID");
    LOAD(name, "mxSmlExDeviceGetName");
    LOAD(memory, "mxSmlExDeviceGetMemoryInfo");
    LOAD(power, "mxSmlExGetPowerUsage");
    LOAD(temperature, "mxSmlExDeviceGetTemperature");
    LOAD(clock, "mxSmlExDeviceGetClockInfo");
#ifdef INFINI_RT_MXSML_HAS_UTILIZATION
    LOAD(utilization, "mxSmlExDeviceGetUtilization");
#endif
#ifdef INFINI_RT_MXSML_HAS_PCIE_THROUGHPUT
    LOAD(throughput, "mxSmlExGetPcieThroughput");
#endif
#undef LOAD
    if (!init || !ex_init) return;
    auto basic = init();
    error = static_cast<int>(basic);
    if (basic != MXSML_Success) {
      status = MetricStatus::kQueryFailed;
      return;
    }
    auto rc = ex_init();
    error = static_cast<int>(rc);
    status = Status(rc);
  }
};
Mxsml& Library() {
  static Mxsml* lib = new Mxsml;
  return *lib;
}
Mapping Map(Mxsml& lib, int ordinal) {
  std::lock_guard<std::mutex> lock(lib.mutex);
  auto it = lib.devices.find(ordinal);
  if (it != lib.devices.end()) return it->second;
  Mapping map;
  if (!lib.count || !lib.info || !lib.by_uuid || !lib.uuid) return map;
  mcDeviceProp_t prop{};
  auto runtime = mcGetDeviceProperties(&prop, ordinal);
  if (runtime != mcSuccess) {
    map.error = static_cast<int>(runtime);
    return map;
  }
  const auto* b = reinterpret_cast<const unsigned char*>(prop.uuid.bytes);
  char expected[64]{};
  std::snprintf(expected, sizeof(expected),
                "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%"
                "02x%02x%02x",
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9],
                b[10], b[11], b[12], b[13], b[14], b[15]);
  bool found = false;
  const auto count = lib.count();
  for (unsigned i = 0; i < count; ++i) {
    mxSmlDeviceInfo_t info{};
    auto rc = lib.info(i, &info);
    // An inaccessible entry could alias the target. Do not guess its identity.
    if (rc != MXSML_Success) {
      map.error = static_cast<int>(rc);
      return map;
    }
    info.uuid[sizeof(info.uuid) - 1] = '\0';
    info.bdfId[sizeof(info.bdfId) - 1] = '\0';
    if (std::strcmp(info.uuid, expected) != 0) continue;
    if (found || info.mode != MXSML_Virtualization_Mode_None) return map;
    unsigned domain = 0, bus = 0, device = 0, function = 0;
    char extra = 0;
    if (std::sscanf(info.bdfId, "%x:%x:%x.%x%c", &domain, &bus, &device,
                    &function, &extra) != 4 ||
        bus > 0xff || device > 0x1f || function > 7)
      return map;
    found = true;
    map.index = i;
    std::snprintf(map.bus, sizeof(map.bus), "%s", info.bdfId);
    map.bus_time = Now();
  }
  if (!found) return map;
  auto rc = lib.by_uuid(expected, &map.device);
  if (rc != MXSMLEX_SUCCESS) {
    map.status = Status(rc);
    map.error = static_cast<int>(rc);
    return map;
  }
  char actual[128]{};
  rc = lib.uuid(map.device, actual, sizeof(actual));
  if (rc != MXSMLEX_SUCCESS) {
    map.status = Status(rc);
    map.error = static_cast<int>(rc);
    return map;
  }
  if (std::strcmp(actual, expected) != 0) return map;
  map.status = MetricStatus::kSuccess;
  map.query_mutex = std::make_shared<std::mutex>();
  lib.devices.emplace(ordinal, map);
  return map;
}
bool Supported(MetricId id) {
  return VendorCandidate(Device::Type::kMetax, id);
}

}  // namespace

QueryStatus QueryMetax(const Device& device, const MetricRequest* requests,
                       std::size_t count, MetricResult* results) {
  int n = 0;
  if (mcGetDeviceCount(&n) != mcSuccess) return QueryStatus::kError;
  if (device.index() >= n) return QueryStatus::kInvalidDevice;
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
  // Serialize calls on the same handle until the vendor's thread contract is
  // verified.
  std::lock_guard<std::mutex> query_lock(*map.query_mutex);
  constexpr auto kCacheSize = kMetricCacheSize;
  std::array<MetricResult, kCacheSize> cache{};
  std::array<bool, kCacheSize> done{};
  bool memory_done = false;
  mxsmlExMemory_t memory{};
  mxSmlExReturn_t memory_status = MXSMLEX_ERROR_FUNCTION_NOT_FOUND;
  std::uint64_t memory_time = 0;
  bool pci_done = false;
  mxSmlPcieInfo_t pci{};
  mxSmlReturn_t pci_status = MXSML_OperationNotSupport;
  std::uint64_t pci_time = 0;
  bool traffic_done[2]{};
  unsigned traffic[2]{};
  mxSmlExReturn_t traffic_status[2]{MXSMLEX_ERROR_FUNCTION_NOT_FOUND,
                                    MXSMLEX_ERROR_FUNCTION_NOT_FOUND};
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
        const unsigned direction = (id == MetricId::kPcieTxThroughput ||
                                    id == MetricId::kPcieTxBandwidthRatio)
                                       ? 0
                                       : 1;
        const bool ratio = id == MetricId::kPcieTxBandwidthRatio ||
                           id == MetricId::kPcieRxBandwidthRatio;
        if (!traffic_done[direction]) {
          traffic_done[direction] = true;
#ifdef INFINI_RT_MXSML_HAS_PCIE_THROUGHPUT
          // Interpret TX/RX relative to the queried device, following the
          // counter names.
          if (lib.throughput)
            traffic_status[direction] =
                lib.throughput(map.device,
                               direction == 0 ? MXSMLEX_PCIE_UTIL_TX_BYTES
                                              : MXSMLEX_PCIE_UTIL_RX_BYTES,
                               &traffic[direction]);
#endif
          traffic_time[direction] = Now();
        }
        out.status = Status(traffic_status[direction]);
        out.backend_error = static_cast<int>(traffic_status[direction]);
        out.observation_time_ns = traffic_time[direction];
        if (out.status == MetricStatus::kSuccess) {
          // MXSML documents KBytes/s; use the decimal SI kilo convention.
          const std::uint64_t bytes_per_second =
              static_cast<std::uint64_t>(traffic[direction]) * 1000;
          if (!ratio) {
            out.type = ValueType::kUint64;
            out.uint64_value = bytes_per_second;
          } else {
            if (!pci_done) {
              pci_done = true;
              if (lib.pcie) pci_status = lib.pcie(map.index, &pci);
              pci_time = Now();
            }
            if (pci_time > out.observation_time_ns)
              out.observation_time_ns = pci_time;
            out.backend_error = static_cast<int>(pci_status);
            if (pci_status == MXSML_PermissionDenied)
              out.status = MetricStatus::kPermissionDenied;
            else if (pci_status == MXSML_OperationNotSupport)
              out.status = MetricStatus::kNotSupported;
            else if (pci_status != MXSML_Success)
              out.status = MetricStatus::kQueryFailed;
            else {
              unsigned gen = pci.speed == 2.5f    ? 1
                             : pci.speed == 5.0f  ? 2
                             : pci.speed == 8.0f  ? 3
                             : pci.speed == 16.0f ? 4
                             : pci.speed == 32.0f ? 5
                                                  : 0;
              std::uint64_t capacity = 0;
              if (!PcieCapacity(gen, pci.width, &capacity))
                out.status = MetricStatus::kNotSupported;
              else {
                out.type = ValueType::kDouble;
                out.double_value =
                    static_cast<double>(bytes_per_second) / capacity;
              }
            }
          }
        }
      }
      results[i] = out;
      continue;
    }
    if (id == MetricId::kPcieLinkGeneration || id == MetricId::kPcieLinkWidth ||
        id == MetricId::kPcieLinkPayloadCapacity) {
      if (!done[index]) {
        done[index] = true;
        out.id = id;
        if (!pci_done) {
          pci_done = true;
          if (lib.pcie) pci_status = lib.pcie(map.index, &pci);
          pci_time = Now();
        }
        out.backend_error = static_cast<int>(pci_status);
        out.observation_time_ns = pci_time;
        if (pci_status == MXSML_PermissionDenied)
          out.status = MetricStatus::kPermissionDenied;
        else if (pci_status == MXSML_OperationNotSupport)
          out.status = MetricStatus::kNotSupported;
        else if (pci_status != MXSML_Success)
          out.status = MetricStatus::kQueryFailed;
        else {
          unsigned gen = pci.speed == 2.5f    ? 1
                         : pci.speed == 5.0f  ? 2
                         : pci.speed == 8.0f  ? 3
                         : pci.speed == 16.0f ? 4
                         : pci.speed == 32.0f ? 5
                                              : 0;
          if ((!gen && id != MetricId::kPcieLinkWidth) ||
              ((!pci.width || pci.width > 32) &&
               id != MetricId::kPcieLinkGeneration))
            out.status = MetricStatus::kNotSupported;
          else {
            out.status = MetricStatus::kSuccess;
            out.type = ValueType::kUint64;
            if (id == MetricId::kPcieLinkGeneration)
              out.uint64_value = gen;
            else if (id == MetricId::kPcieLinkWidth)
              out.uint64_value = pci.width;
            else if (!PcieCapacity(gen, pci.width, &out.uint64_value)) {
              out.status = MetricStatus::kNotSupported;
              out.type = ValueType::kNone;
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
      auto rc = MXSMLEX_ERROR_FUNCTION_NOT_FOUND;
      unsigned value = 0;
      char text[128]{};
      if (id == MetricId::kPciBusId) {
        std::snprintf(text, sizeof(text), "%s", map.bus);
        rc = MXSMLEX_SUCCESS;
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
      else if (id == MetricId::kComputeUtilizationRatio) {
#ifdef INFINI_RT_MXSML_HAS_UTILIZATION
        mxsmlExUtilization_t util{};
        rc = lib.utilization ? lib.utilization(map.device, &util) : rc;
        value = util.gpu;
#endif
      } else if (id == MetricId::kChipTemperature)
        rc = lib.temperature
                 ? lib.temperature(map.device, MXSMLEX_TEMPERATURE_GPU, &value)
                 : rc;
      else if (id == MetricId::kCoreClock || id == MetricId::kMemoryClock)
        rc = lib.clock
                 ? lib.clock(map.device,
                             id == MetricId::kCoreClock ? MXSMLEX_CLOCK_SM
                                                        : MXSMLEX_CLOCK_MEM,
                             &value)
                 : rc;
      out.status = Status(rc);
      out.backend_error = static_cast<int>(rc);
      out.observation_time_ns = Now();
      if (id == MetricId::kPciBusId) out.observation_time_ns = map.bus_time;
      if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
          id == MetricId::kMemoryUsedRatio)
        out.observation_time_ns = memory_time;
      if (rc == MXSMLEX_SUCCESS) {
        if (id == MetricId::kComputeUtilizationRatio && !ValidPercent(value)) {
          out.status = MetricStatus::kQueryFailed;
          results[i] = out;
          continue;
        }
        if ((id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
             id == MetricId::kMemoryUsedRatio) &&
            (memory.total == 0 || memory.free > memory.total)) {
          out.status = MetricStatus::kQueryFailed;
          results[i] = out;
          continue;
        }
        if (id == MetricId::kDeviceName || id == MetricId::kDeviceUuid ||
            id == MetricId::kPciBusId) {
          out.type = ValueType::kString;
          std::snprintf(out.string_value, sizeof(out.string_value), "%s", text);
        } else if (id == MetricId::kMemoryUsedRatio) {
          if (!memory.total || memory.free > memory.total)
            out.status = MetricStatus::kQueryFailed;
          else {
            out.type = ValueType::kDouble;
            out.double_value =
                double(memory.total - memory.free) / memory.total;
          }
        } else if (id == MetricId::kPowerUsage ||
                   id == MetricId::kComputeUtilizationRatio) {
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
