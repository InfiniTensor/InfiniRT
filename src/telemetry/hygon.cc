#include "capabilities.h"
#include "common.h"
#include "pcie_capacity.h"
#include "telemetry_backend.h"
// clang-format off
#include <cuda_runtime_api.h>
#include <rocm_smi.h>
// clang-format on
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>

namespace infini::rt::telemetry::detail {
namespace {
MetricStatus Status(rsmi_status_t status) {
  if (status == RSMI_STATUS_SUCCESS) return MetricStatus::kSuccess;
  if (status == RSMI_STATUS_NOT_SUPPORTED ||
      status == RSMI_STATUS_NOT_YET_IMPLEMENTED)
    return MetricStatus::kNotSupported;
  if (status == RSMI_STATUS_PERMISSION) return MetricStatus::kPermissionDenied;
  return MetricStatus::kQueryFailed;
}

struct Mapping {
  MetricStatus status{MetricStatus::kDeviceUnmappable};
  int error{};
  std::uint32_t index{};
  char bus[32]{};
  std::uint64_t time{};
  std::shared_ptr<std::mutex> query_mutex;
};

struct Rsmi {
  void* so{};
  MetricStatus status{MetricStatus::kLibraryUnavailable};
  int error{};
  decltype(&rsmi_init) init{};
  decltype(&rsmi_num_monitor_devices) count{};
  decltype(&rsmi_dev_pci_id_get) pci_id{};
#ifdef INFINI_RT_RSMI_HAS_NAME
  decltype(&rsmi_dev_name_get) name{};
#endif
#ifdef INFINI_RT_RSMI_HAS_MEMORY_TOTAL
  decltype(&rsmi_dev_memory_total_get) total{};
#endif
#ifdef INFINI_RT_RSMI_HAS_MEMORY_USAGE
  decltype(&rsmi_dev_memory_usage_get) used{};
#endif
#ifdef INFINI_RT_RSMI_HAS_COMPUTE
  decltype(&rsmi_dev_busy_percent_get) compute{};
#endif
#ifdef INFINI_RT_RSMI_HAS_MEMORY_BUSY
  decltype(&rsmi_dev_memory_busy_percent_get) memory_busy{};
#endif
#ifdef INFINI_RT_RSMI_HAS_CLOCK
  decltype(&rsmi_dev_gpu_clk_freq_get) clock{};
#endif
#ifdef INFINI_RT_RSMI_HAS_POWER
  decltype(&rsmi_dev_power_ave_get) power{};
#endif
#ifdef INFINI_RT_RSMI_HAS_POWER_GET
  decltype(&rsmi_dev_power_get) power_get{};
#endif
#ifdef INFINI_RT_RSMI_HAS_POWER_CAP
  decltype(&rsmi_dev_power_cap_get) power_cap{};
#endif
#ifdef INFINI_RT_RSMI_HAS_TEMPERATURE
  decltype(&rsmi_dev_temp_metric_get) temperature{};
#endif
#ifdef INFINI_RT_RSMI_HAS_PCIE
  decltype(&rsmi_dev_pci_bandwidth_get) pcie{};
#endif
  std::mutex mutex;
  std::map<int, Mapping> devices;
  Rsmi() {
    so = dlopen("librocm_smi64.so", RTLD_NOW | RTLD_LOCAL);
    // Runtime-only installations may omit the unversioned library link.
    if (!so) so = dlopen("librocm_smi64.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!so) so = dlopen("librocm_smi64.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!so) return;
#define LOAD(member, name) member = Symbol<decltype(member)>(so, name)
    LOAD(init, "rsmi_init");
    LOAD(count, "rsmi_num_monitor_devices");
    LOAD(pci_id, "rsmi_dev_pci_id_get");
#ifdef INFINI_RT_RSMI_HAS_NAME
    LOAD(name, "rsmi_dev_name_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_MEMORY_TOTAL
    LOAD(total, "rsmi_dev_memory_total_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_MEMORY_USAGE
    LOAD(used, "rsmi_dev_memory_usage_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_COMPUTE
    LOAD(compute, "rsmi_dev_busy_percent_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_MEMORY_BUSY
    LOAD(memory_busy, "rsmi_dev_memory_busy_percent_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_CLOCK
    LOAD(clock, "rsmi_dev_gpu_clk_freq_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_POWER
    LOAD(power, "rsmi_dev_power_ave_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_POWER_GET
    LOAD(power_get, "rsmi_dev_power_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_POWER_CAP
    LOAD(power_cap, "rsmi_dev_power_cap_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_TEMPERATURE
    LOAD(temperature, "rsmi_dev_temp_metric_get");
#endif
#ifdef INFINI_RT_RSMI_HAS_PCIE
    LOAD(pcie, "rsmi_dev_pci_bandwidth_get");
#endif
#undef LOAD
    if (!init || !count || !pci_id) return;
    auto rc = init(0);
    error = static_cast<int>(rc);
    status = Status(rc);
  }
};
// Deliberately process-lifetime: no shutdown can race an in-flight query.
Rsmi& Library() {
  static Rsmi* instance = new Rsmi;
  return *instance;
}

bool ParseBus(const char* bus, std::uint64_t* bdf) {
  unsigned domain, b, d, f;
  char extra;
  if (std::sscanf(bus, "%x:%x:%x.%x%c", &domain, &b, &d, &f, &extra) != 4 ||
      b > 255 || d > 31 || f > 7)
    return false;
  *bdf = (std::uint64_t{domain} << 32) | (std::uint64_t{b} << 8) | (d << 3) | f;
  return true;
}

Mapping Map(Rsmi& lib, int ordinal, int runtime_count) {
  std::lock_guard<std::mutex> lock(lib.mutex);
  auto it = lib.devices.find(ordinal);
  if (it != lib.devices.end()) return it->second;
  Mapping map;
  auto cuda = cudaDeviceGetPCIBusId(map.bus, sizeof(map.bus), ordinal);
  if (cuda != cudaSuccess) {
    map.error = static_cast<int>(cuda);
    return map;
  }
  std::uint64_t expected = 0;
  if (!ParseBus(map.bus, &expected)) return map;
  // Reject ambiguous CUDA-visible identities, even with an explicit scope
  // assertion.
  for (int i = 0; i < runtime_count; ++i) {
    if (i == ordinal) continue;
    char other[32]{};
    std::uint64_t other_id = 0;
    if (cudaDeviceGetPCIBusId(other, sizeof(other), i) != cudaSuccess ||
        !ParseBus(other, &other_id) || other_id == expected)
      return map;
  }
  std::uint32_t count = 0;
  auto rc = lib.count(&count);
  if (rc != RSMI_STATUS_SUCCESS) {
    map.status = Status(rc);
    map.error = static_cast<int>(rc);
    return map;
  }
  unsigned matches = 0;
  constexpr std::uint64_t kPartitionMask = 0xf0000000ULL;
  constexpr std::uint64_t kReservedMask = 0x0fff0000ULL;
  for (std::uint32_t i = 0; i < count; ++i) {
    std::uint64_t bdf = 0;
    rc = lib.pci_id(i, &bdf);
    // An unreadable entry might be another matching device; do not guess.
    if (rc != RSMI_STATUS_SUCCESS) {
      map.status = Status(rc);
      map.error = static_cast<int>(rc);
      return map;
    }
    if ((bdf & ~(kPartitionMask | kReservedMask)) != expected) continue;
    if ((bdf & (kPartitionMask | kReservedMask)) != 0 || ++matches != 1)
      return map;
    map.index = i;
  }
  if (matches != 1) return map;
  map.time = Now();
  map.status = MetricStatus::kSuccess;
  map.query_mutex = std::make_shared<std::mutex>();
  lib.devices.emplace(ordinal, map);
  return map;
}
bool Supported(MetricId id) {
  return VendorCandidate(Device::Type::kHygon, id);
}
}  // namespace

QueryStatus QueryHygon(const Device& device, const MetricRequest* requests,
                       std::size_t count, MetricResult* results) {
  int runtime_count = 0;
  if (cudaGetDeviceCount(&runtime_count) != cudaSuccess)
    return QueryStatus::kError;
  if (device.index() >= runtime_count) return QueryStatus::kInvalidDevice;
#ifndef INFINI_RT_HYGON_ASSUME_WHOLE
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
    map = Map(lib, device.index(), runtime_count);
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
  std::lock_guard<std::mutex> lock(*map.query_mutex);
  std::array<MetricResult, kMetricCacheSize> cache{};
  std::array<bool, kMetricCacheSize> done{};
  bool total_done = false, used_done = false;
  std::uint64_t total = 0, used = 0, total_time = 0, used_time = 0;
  rsmi_status_t total_rc = RSMI_STATUS_NOT_SUPPORTED,
                used_rc = RSMI_STATUS_NOT_SUPPORTED;
#ifdef INFINI_RT_RSMI_HAS_PCIE
  bool pcie_done = false;
  rsmi_pcie_bandwidth_t pcie{};
  rsmi_status_t pcie_rc = RSMI_STATUS_NOT_SUPPORTED;
  std::uint64_t pcie_time = 0;
#endif
  for (std::size_t i = 0; i < count; ++i) {
    auto id = requests[i].id;
    if (!Supported(id)) continue;
    auto index = static_cast<std::size_t>(id);
    if (index >= cache.size()) {
      results[i].status = MetricStatus::kNotSupported;
      continue;
    }
    auto& out = cache[index];
    if (done[index]) {
      results[i] = out;
      continue;
    }
    done[index] = true;
    out.id = id;
    out.status = MetricStatus::kNotSupported;
    rsmi_status_t rc = RSMI_STATUS_NOT_SUPPORTED;
    if (id == MetricId::kPciBusId) {
      std::snprintf(out.string_value, sizeof(out.string_value), "%s", map.bus);
      out.type = ValueType::kString;
      out.status = MetricStatus::kSuccess;
      out.observation_time_ns = map.time;
    } else if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
               id == MetricId::kMemoryUsedRatio) {
      if (!total_done) {
        total_done = true;
#ifdef INFINI_RT_RSMI_HAS_MEMORY_TOTAL
        if (lib.total) {
          total_rc = lib.total(map.index, RSMI_MEM_TYPE_VRAM, &total);
          total_time = Now();
        }
#endif
      }
      if (id != MetricId::kMemoryTotal && !used_done) {
        used_done = true;
#ifdef INFINI_RT_RSMI_HAS_MEMORY_USAGE
        if (lib.used) {
          used_rc = lib.used(map.index, RSMI_MEM_TYPE_VRAM, &used);
          used_time = Now();
        }
#endif
      }
      rc = total_rc != RSMI_STATUS_SUCCESS
               ? total_rc
               : (id == MetricId::kMemoryTotal ? total_rc : used_rc);
      out.status = Status(rc);
      out.backend_error = static_cast<int>(rc);
      out.observation_time_ns =
          id == MetricId::kMemoryTotal ? total_time : used_time;
      if (rc == RSMI_STATUS_SUCCESS) {
        if (!total || total == std::numeric_limits<std::uint64_t>::max() ||
            (id != MetricId::kMemoryTotal && used > total))
          out.status = MetricStatus::kQueryFailed;
        else if (id == MetricId::kMemoryUsedRatio) {
          out.type = ValueType::kDouble;
          out.double_value = static_cast<double>(used) / total;
        } else {
          out.type = ValueType::kUint64;
          out.uint64_value =
              id == MetricId::kMemoryTotal ? total : total - used;
        }
      }
    } else if (id == MetricId::kComputeUtilizationRatio ||
               id == MetricId::kMemoryUtilizationRatio) {
      std::uint32_t value = 0;
#ifdef INFINI_RT_RSMI_HAS_COMPUTE
      if (id == MetricId::kComputeUtilizationRatio && lib.compute) {
        rc = lib.compute(map.index, &value);
        out.observation_time_ns = Now();
      }
#endif
#ifdef INFINI_RT_RSMI_HAS_MEMORY_BUSY
      if (id == MetricId::kMemoryUtilizationRatio && lib.memory_busy) {
        rc = lib.memory_busy(map.index, &value);
        out.observation_time_ns = Now();
      }
#endif
      out.status = Status(rc);
      out.backend_error = static_cast<int>(rc);
      if (rc == RSMI_STATUS_SUCCESS) {
        if (!ValidPercent(value))
          out.status = MetricStatus::kQueryFailed;
        else {
          out.type = ValueType::kDouble;
          out.double_value = PercentRatio(value);
        }
      }
    } else if (id == MetricId::kDeviceName) {
#ifdef INFINI_RT_RSMI_HAS_NAME
      if (lib.name) {
        rc = lib.name(map.index, out.string_value, sizeof(out.string_value));
        out.observation_time_ns = Now();
      }
#endif
      out.string_value[sizeof(out.string_value) - 1] = '\0';
      out.status = Status(rc);
      out.backend_error = static_cast<int>(rc);
      if (rc == RSMI_STATUS_SUCCESS) out.type = ValueType::kString;
    } else if (id == MetricId::kCoreClock || id == MetricId::kMemoryClock) {
#ifdef INFINI_RT_RSMI_HAS_CLOCK
      rsmi_frequencies_t f{};
      if (lib.clock) {
        rc = lib.clock(
            map.index,
            id == MetricId::kCoreClock ? RSMI_CLK_TYPE_SYS : RSMI_CLK_TYPE_MEM,
            &f);
        out.observation_time_ns = Now();
      }
      if (rc == RSMI_STATUS_SUCCESS) {
        if (f.current >= f.num_supported ||
            f.current >= RSMI_MAX_NUM_FREQUENCIES || !f.frequency[f.current] ||
            f.frequency[f.current] == std::numeric_limits<std::uint64_t>::max())
          out.status = MetricStatus::kQueryFailed;
        else {
          out.status = MetricStatus::kSuccess;
          out.type = ValueType::kUint64;
          out.uint64_value = f.frequency[f.current] / 1000000;
        }
      } else
#endif
        out.status = Status(rc);
      out.backend_error = static_cast<int>(rc);
    } else if (id == MetricId::kPowerUsage || id == MetricId::kPowerLimit ||
               id == MetricId::kChipTemperature) {
      std::uint64_t value = 0;
#ifdef INFINI_RT_RSMI_HAS_POWER
      if (id == MetricId::kPowerUsage && lib.power) {
        rc = lib.power(map.index, 0, &value);
        out.observation_time_ns = Now();
      }
#endif
#ifdef INFINI_RT_RSMI_HAS_POWER_GET
      if (id == MetricId::kPowerUsage && lib.power_get &&
          (rc == RSMI_STATUS_NOT_SUPPORTED ||
           rc == RSMI_STATUS_NOT_YET_IMPLEMENTED)) {
        RSMI_POWER_TYPE type = RSMI_INVALID_POWER;
        value = 0;
        rc = lib.power_get(map.index, &value, &type);
        out.observation_time_ns = Now();
        if (rc == RSMI_STATUS_SUCCESS && type != RSMI_AVERAGE_POWER &&
            type != RSMI_CURRENT_POWER) {
          out.status = MetricStatus::kQueryFailed;
          results[i] = out;
          continue;
        }
      }
#endif
#ifdef INFINI_RT_RSMI_HAS_POWER_CAP
      if (id == MetricId::kPowerLimit && lib.power_cap) {
        rc = lib.power_cap(map.index, 0, &value);
        out.observation_time_ns = Now();
      }
#endif
#ifdef INFINI_RT_RSMI_HAS_TEMPERATURE
      std::int64_t temp = 0;
      if (id == MetricId::kChipTemperature && lib.temperature) {
        rc = lib.temperature(map.index, RSMI_TEMP_TYPE_EDGE, RSMI_TEMP_CURRENT,
                             &temp);
        out.observation_time_ns = Now();
        if (rc == RSMI_STATUS_SUCCESS &&
            (temp < 0 || temp == std::numeric_limits<std::int64_t>::max())) {
          out.status = MetricStatus::kQueryFailed;
          results[i] = out;
          continue;
        }
        value = static_cast<std::uint64_t>(temp);
      }
#endif
      out.status = Status(rc);
      out.backend_error = static_cast<int>(rc);
      if (rc == RSMI_STATUS_SUCCESS) {
        if (value == std::numeric_limits<std::uint64_t>::max())
          out.status = MetricStatus::kQueryFailed;
        else if (id == MetricId::kChipTemperature) {
          out.type = ValueType::kUint64;
          out.uint64_value = value / 1000;
        } else {
          out.type = ValueType::kDouble;
          out.double_value = static_cast<double>(value) / 1000000.0;
        }
      }
    } else {
#ifdef INFINI_RT_RSMI_HAS_PCIE
      if (!pcie_done) {
        pcie_done = true;
        if (lib.pcie) {
          pcie_rc = lib.pcie(map.index, &pcie);
          pcie_time = Now();
        }
      }
      rc = pcie_rc;
      out.observation_time_ns = pcie_time;
      if (rc == RSMI_STATUS_SUCCESS) {
        auto current = pcie.transfer_rate.current;
        if (current >= pcie.transfer_rate.num_supported ||
            current >= RSMI_MAX_NUM_FREQUENCIES)
          out.status = MetricStatus::kQueryFailed;
        else {
          const auto rate = pcie.transfer_rate.frequency[current];
          const auto lanes = pcie.lanes[current];
          unsigned gen = rate == 2500000000ULL    ? 1
                         : rate == 5000000000ULL  ? 2
                         : rate == 8000000000ULL  ? 3
                         : rate == 16000000000ULL ? 4
                         : rate == 32000000000ULL ? 5
                                                  : 0;
          std::uint64_t capacity = 0;
          if (!gen || !PcieCapacity(gen, lanes, &capacity))
            out.status = MetricStatus::kNotSupported;
          else {
            out.status = MetricStatus::kSuccess;
            out.type = ValueType::kUint64;
            out.uint64_value = id == MetricId::kPcieLinkGeneration ? gen
                               : id == MetricId::kPcieLinkWidth    ? lanes
                                                                   : capacity;
          }
        }
      } else
#endif
        out.status = Status(rc);
      out.backend_error = static_cast<int>(rc);
    }
    results[i] = out;
  }
  return QueryStatus::kSuccess;
}
}  // namespace infini::rt::telemetry::detail
