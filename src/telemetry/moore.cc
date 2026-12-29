#include "capabilities.h"
#include "common.h"
#include "pcie_capacity.h"
#include "telemetry_backend.h"

// clang-format off
#include <musa_runtime.h>
#if __has_include(<mtml.h>)
#include <mtml.h>
#else
#include <mtml_2.2.0.h>
#endif
// clang-format on

#include <array>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace infini::rt::telemetry::detail {
namespace {
MetricStatus Status(MtmlReturn rc) {
  if (rc == MTML_SUCCESS) return MetricStatus::kSuccess;
  if (rc == MTML_ERROR_NOT_SUPPORTED) return MetricStatus::kNotSupported;
  if (rc == MTML_ERROR_NO_PERMISSION) return MetricStatus::kPermissionDenied;
  return MetricStatus::kQueryFailed;
}
bool SameBus(const char* a, const char* b) {
  unsigned ad, ab, av, af, bd, bb, bv, bf;
  char tail;
  return std::sscanf(a, "%x:%x:%x.%x%c", &ad, &ab, &av, &af, &tail) == 4 &&
         std::sscanf(b, "%x:%x:%x.%x%c", &bd, &bb, &bv, &bf, &tail) == 4 &&
         ad == bd && ab == bb && av == bv && af == bf;
}
struct Mapping {
  MtmlDevice* device{};
  MetricStatus status{MetricStatus::kDeviceUnmappable};
  int error{};
  MtmlGpu* gpu{};
  MtmlMemory* memory{};
  std::shared_ptr<std::mutex> query_mutex;
  bool gpu_initialized{}, memory_initialized{};
  MtmlReturn gpu_status{MTML_ERROR_NOT_SUPPORTED},
      memory_status{MTML_ERROR_NOT_SUPPORTED};
};
struct Mtml {
  void* so{};
  MtmlLibrary* library{};
  MetricStatus status{MetricStatus::kLibraryUnavailable};
  int error{};
  decltype(&mtmlLibraryInit) init{};
  decltype(&mtmlLibraryInitDeviceByUuid) by_uuid{};
  decltype(&mtmlDeviceGetUUID) uuid{};
  decltype(&mtmlDeviceGetPciInfo) pci{};
  decltype(&mtmlDeviceCountActiveVirtDevices) active_virtual{};
  decltype(&mtmlDeviceGetMpcMode) mpc_mode{};
  decltype(&mtmlDeviceGetName) name{};
  decltype(&mtmlDeviceGetPowerUsage) power{};
  decltype(&mtmlDeviceInitGpu) gpu{};
  decltype(&mtmlGpuGetTemperature) temperature{};
  decltype(&mtmlGpuGetClock) core_clock{};
#ifdef INFINI_RT_MTML_HAS_UTILIZATION
  decltype(&mtmlGpuGetUtilization) utilization{};
#endif
  decltype(&mtmlDeviceInitMemory) memory{};
  decltype(&mtmlMemoryGetTotal) total{};
  decltype(&mtmlMemoryGetUsed) used{};
  decltype(&mtmlMemoryGetClock) memory_clock{};
  std::mutex mutex;
  std::map<int, Mapping> devices;
  Mtml() {
    so = dlopen("libmtml.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!so) so = dlopen("libmtml.so", RTLD_NOW | RTLD_LOCAL);
    if (!so) return;
#define LOAD(x, n) x = Symbol<decltype(x)>(so, n)
    LOAD(init, "mtmlLibraryInit");
    LOAD(by_uuid, "mtmlLibraryInitDeviceByUuid");
    LOAD(uuid, "mtmlDeviceGetUUID");
    LOAD(pci, "mtmlDeviceGetPciInfo");
    LOAD(active_virtual, "mtmlDeviceCountActiveVirtDevices");
    LOAD(mpc_mode, "mtmlDeviceGetMpcMode");
    LOAD(name, "mtmlDeviceGetName");
    LOAD(power, "mtmlDeviceGetPowerUsage");
    LOAD(gpu, "mtmlDeviceInitGpu");
    LOAD(temperature, "mtmlGpuGetTemperature");
    LOAD(core_clock, "mtmlGpuGetClock");
    LOAD(memory, "mtmlDeviceInitMemory");
#ifdef INFINI_RT_MTML_HAS_UTILIZATION
    LOAD(utilization, "mtmlGpuGetUtilization");
#endif
    LOAD(total, "mtmlMemoryGetTotal");
    LOAD(used, "mtmlMemoryGetUsed");
    LOAD(memory_clock, "mtmlMemoryGetClock");
#undef LOAD
    if (!init) return;
    auto rc = init(&library);
    error = static_cast<int>(rc);
    status = Status(rc);
  }
};
// Keep vendor objects alive for the process: shutdown cannot race active
// queries.
Mtml& Library() {
  static Mtml* value = new Mtml;
  return *value;
}

Mapping Map(Mtml& lib, int ordinal) {
  std::lock_guard<std::mutex> lock(lib.mutex);
  auto it = lib.devices.find(ordinal);
  if (it != lib.devices.end()) return it->second;
  Mapping out;
  if (!lib.by_uuid || !lib.uuid || !lib.pci || !lib.active_virtual ||
      !lib.mpc_mode)
    return out;
  musaDeviceProp prop{};
  char bus[32]{};
  auto rc = musaGetDeviceProperties(&prop, ordinal);
  if (rc != musaSuccess) {
    out.error = static_cast<int>(rc);
    return out;
  }
  rc = musaDeviceGetPCIBusId(bus, sizeof(bus), ordinal);
  if (rc != musaSuccess) {
    out.error = static_cast<int>(rc);
    return out;
  }
  const auto* b = reinterpret_cast<const unsigned char*>(prop.uuid.bytes);
  char text[40]{};
  std::snprintf(
      text, sizeof(text),
      "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
      b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11],
      b[12], b[13], b[14], b[15]);
  auto mr = lib.by_uuid(lib.library, text, &out.device);
  if (mr != MTML_SUCCESS) {
    out.status = Status(mr);
    out.error = static_cast<int>(mr);
    return out;
  }
  unsigned active = 0;
  mr = lib.active_virtual(out.device, &active);
  if (mr != MTML_SUCCESS && mr != MTML_ERROR_NOT_SUPPORTED) {
    out.status = Status(mr);
    out.error = static_cast<int>(mr);
    return out;
  }
  if (mr == MTML_SUCCESS && active != 0) return out;
  MtmlMpcMode mode = MTML_DEVICE_MPC_DISABLE;
  mr = lib.mpc_mode(out.device, &mode);
  // The published getter does not say that NOT_SUPPORTED proves MPC is off.
  if (mr == MTML_ERROR_NOT_SUPPORTED) {
    out.error = static_cast<int>(mr);
    return out;
  }
  if (mr != MTML_SUCCESS) {
    out.status = Status(mr);
    out.error = static_cast<int>(mr);
    return out;
  }
  if (mode != MTML_DEVICE_MPC_DISABLE) return out;
  char verified[128]{};
  MtmlPciInfo info{};
  mr = lib.uuid(out.device, verified, sizeof(verified));
  if (mr == MTML_SUCCESS && std::string(verified) == text)
    mr = lib.pci(out.device, &info);
  else {
    if (mr != MTML_SUCCESS) out.status = Status(mr);
    out.error = static_cast<int>(mr);
    return out;
  }
  if (mr != MTML_SUCCESS) {
    out.status = Status(mr);
    out.error = static_cast<int>(mr);
    return out;
  }
  if (!SameBus(bus, info.sbdf)) return out;
  out.status = MetricStatus::kSuccess;
  out.query_mutex = std::make_shared<std::mutex>();
  lib.devices.emplace(ordinal, out);
  return out;
}
MtmlReturn Gpu(Mtml& lib, int ordinal, MtmlGpu** gpu) {
  std::lock_guard<std::mutex> lock(lib.mutex);
  auto& map = lib.devices.at(ordinal);
  if (!map.gpu_initialized) {
    map.gpu_initialized = true;
    if (lib.gpu) map.gpu_status = lib.gpu(map.device, &map.gpu);
  }
  *gpu = map.gpu;
  return map.gpu_status;
}
MtmlReturn Memory(Mtml& lib, int ordinal, MtmlMemory** memory) {
  std::lock_guard<std::mutex> lock(lib.mutex);
  auto& map = lib.devices.at(ordinal);
  if (!map.memory_initialized) {
    map.memory_initialized = true;
    if (lib.memory) map.memory_status = lib.memory(map.device, &map.memory);
  }
  *memory = map.memory;
  return map.memory_status;
}

bool Supported(MetricId id) {
  return VendorCandidate(Device::Type::kMoore, id);
}

}  // namespace

QueryStatus QueryMoore(const Device& device, const MetricRequest* requests,
                       std::size_t count, MetricResult* results) {
  int n = 0;
  if (musaGetDeviceCount(&n) != musaSuccess) return QueryStatus::kError;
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
  // Vendor headers do not establish whether a handle supports concurrent calls.
  std::lock_guard<std::mutex> query_lock(*map.query_mutex);
  constexpr auto kCacheSize = kMetricCacheSize;
  std::array<MetricResult, kCacheSize> cache{};
  std::array<bool, kCacheSize> done{};
  MtmlGpu* gpu = nullptr;
  MtmlMemory* mem = nullptr;
  MtmlReturn gpu_rc = MTML_ERROR_NOT_SUPPORTED,
             mem_rc = MTML_ERROR_NOT_SUPPORTED;
  bool gpu_init = false, mem_init = false;
  bool total_done = false, used_done = false;
  unsigned long long total_value = 0, used_value = 0;
  MtmlReturn total_status = MTML_ERROR_NOT_SUPPORTED,
             used_status = MTML_ERROR_NOT_SUPPORTED;
  std::uint64_t total_time = 0, used_time = 0;
  bool pci_done = false;
  MtmlPciInfo pci_info{};
  MtmlReturn pci_status = MTML_ERROR_NOT_SUPPORTED;
  std::uint64_t pci_time = 0;
  for (std::size_t i = 0; i < count; ++i) {
    auto id = requests[i].id;
    if (!Supported(id)) continue;
    const auto index = static_cast<unsigned>(id);
    if (index >= cache.size()) {
      results[i].status = MetricStatus::kNotSupported;
      continue;
    }
    auto& out = cache[index];
    if (!done[index]) {
      done[index] = true;
      out.id = id;
      MtmlReturn rc = MTML_ERROR_NOT_SUPPORTED;
      unsigned int u = 0;
      int s = 0;
      unsigned long long a = 0, b = 0;
      char str[128]{};
      if (id == MetricId::kDeviceName)
        rc = lib.name ? lib.name(map.device, str, sizeof(str))
                      : MTML_ERROR_NOT_SUPPORTED;
      else if (id == MetricId::kDeviceUuid)
        rc = lib.uuid ? lib.uuid(map.device, str, sizeof(str))
                      : MTML_ERROR_NOT_SUPPORTED;
      else if (id == MetricId::kPowerUsage)
        rc = lib.power ? lib.power(map.device, &u) : MTML_ERROR_NOT_SUPPORTED;
      else if (id == MetricId::kPciBusId ||
               id == MetricId::kPcieLinkGeneration ||
               id == MetricId::kPcieLinkWidth ||
               id == MetricId::kPcieLinkPayloadCapacity) {
        if (!pci_done) {
          pci_done = true;
          if (lib.pci) pci_status = lib.pci(map.device, &pci_info);
          pci_time = Now();
        }
        rc = pci_status;
        if (rc == MTML_SUCCESS) {
          std::snprintf(str, sizeof(str), "%s", pci_info.sbdf);
          u = id == MetricId::kPcieLinkGeneration ? pci_info.pciCurGen
                                                  : pci_info.pciCurWidth;
        }
      } else if (id == MetricId::kChipTemperature ||
                 id == MetricId::kCoreClock ||
                 id == MetricId::kComputeUtilizationRatio) {
        if (!gpu_init) {
          gpu_init = true;
          gpu_rc = Gpu(lib, device.index(), &gpu);
        }
        rc = gpu_rc;
        if (rc == MTML_SUCCESS) {
          if (id == MetricId::kChipTemperature)
            rc = lib.temperature ? lib.temperature(gpu, &s)
                                 : MTML_ERROR_NOT_SUPPORTED;
          else if (id == MetricId::kCoreClock)
            rc = lib.core_clock ? lib.core_clock(gpu, &u)
                                : MTML_ERROR_NOT_SUPPORTED;
          else {
#ifdef INFINI_RT_MTML_HAS_UTILIZATION
            rc = lib.utilization ? lib.utilization(gpu, &u)
                                 : MTML_ERROR_NOT_SUPPORTED;
#else
            rc = MTML_ERROR_NOT_SUPPORTED;
#endif
          }
        }
      } else {
        if (!mem_init) {
          mem_init = true;
          mem_rc = Memory(lib, device.index(), &mem);
        }
        rc = mem_rc;
        if (rc == MTML_SUCCESS && id == MetricId::kMemoryClock)
          rc = lib.memory_clock ? lib.memory_clock(mem, &u)
                                : MTML_ERROR_NOT_SUPPORTED;
        else if (rc == MTML_SUCCESS) {
          if (!total_done) {
            total_done = true;
            if (lib.total) total_status = lib.total(mem, &total_value);
            total_time = Now();
          }
          rc = total_status;
          a = total_value;
          if (rc == MTML_SUCCESS && id != MetricId::kMemoryTotal) {
            if (!used_done) {
              used_done = true;
              if (lib.used) used_status = lib.used(mem, &used_value);
              used_time = Now();
            }
            rc = used_status;
            b = used_value;
          }
          if (rc == MTML_SUCCESS && (a == 0 || b > a)) rc = MTML_ERROR_UNKNOWN;
        }
      }
      out.status = Status(rc);
      out.backend_error = static_cast<int>(rc);
      out.observation_time_ns = Now();
      if (id == MetricId::kMemoryTotal && total_done)
        out.observation_time_ns = total_time;
      if ((id == MetricId::kMemoryFree || id == MetricId::kMemoryUsedRatio) &&
          used_done)
        out.observation_time_ns = used_time;
      if (id == MetricId::kPciBusId || id == MetricId::kPcieLinkGeneration ||
          id == MetricId::kPcieLinkWidth ||
          id == MetricId::kPcieLinkPayloadCapacity)
        out.observation_time_ns = pci_time;
      if (rc == MTML_SUCCESS) {
        if (id == MetricId::kComputeUtilizationRatio && !ValidPercent(u)) {
          out.status = MetricStatus::kQueryFailed;
          results[i] = out;
          continue;
        }
        if ((id == MetricId::kPcieLinkGeneration && u == 0) ||
            (id == MetricId::kPcieLinkWidth && (u == 0 || u > 32))) {
          out.status = MetricStatus::kQueryFailed;
          results[i] = out;
          continue;
        }
        if (id == MetricId::kDeviceName || id == MetricId::kDeviceUuid ||
            id == MetricId::kPciBusId) {
          out.type = ValueType::kString;
          std::snprintf(out.string_value, sizeof(out.string_value), "%s", str);
        } else if (id == MetricId::kPcieLinkPayloadCapacity) {
          if (!PcieCapacity(pci_info.pciCurGen, pci_info.pciCurWidth,
                            &out.uint64_value))
            out.status = MetricStatus::kNotSupported;
          else
            out.type = ValueType::kUint64;
        } else if (id == MetricId::kPowerUsage ||
                   id == MetricId::kMemoryUsedRatio ||
                   id == MetricId::kComputeUtilizationRatio) {
          out.type = ValueType::kDouble;
          out.double_value = id == MetricId::kPowerUsage ? u / 1000.0
                             : id == MetricId::kComputeUtilizationRatio
                                 ? PercentRatio(u)
                                 : static_cast<double>(b) / a;
        } else if (id == MetricId::kChipTemperature && s < 0)
          out.status = MetricStatus::kQueryFailed;
        else {
          out.type = ValueType::kUint64;
          out.uint64_value = id == MetricId::kMemoryTotal  ? a
                             : id == MetricId::kMemoryFree ? a - b
                             : id == MetricId::kChipTemperature
                                 ? static_cast<unsigned>(s)
                                 : u;
        }
      }
    }
    results[i] = out;
  }
  return QueryStatus::kSuccess;
}
}  // namespace infini::rt::telemetry::detail
