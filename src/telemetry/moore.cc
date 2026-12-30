#include "vendor.h"

// clang-format off
#include <musa_runtime.h>
#if __has_include(<mtml.h>)
#include <mtml.h>
#else
#include <mtml_2.2.0.h>
#endif
// clang-format on

#include <cstdio>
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

// Keep vendor objects alive until process exit to protect active queries.
Mtml& Library() {
  static Mtml* value = new Mtml;
  return *value;
}

Mapping Map(Mtml& lib, int ordinal) {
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
  // `MTML_ERROR_NOT_SUPPORTED` does not establish that MPC is off.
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
  return out;
}

}  // namespace

void QueryMoore(const QueryContext& query) {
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
  ReadBatch(query, [&](MetricId id, MetricResult& out) {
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
    else if (id == MetricId::kPciBusId || id == MetricId::kPcieLinkGeneration ||
             id == MetricId::kPcieLinkWidth) {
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
    } else if (id == MetricId::kChipTemperature || id == MetricId::kCoreClock ||
               id == MetricId::kComputeUtilizationRatio) {
      if (!gpu_init) {
        gpu_init = true;
        gpu_rc = lib.gpu ? lib.gpu(map.device, &gpu) : MTML_ERROR_NOT_SUPPORTED;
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
        mem_rc = lib.memory ? lib.memory(map.device, &mem)
                            : MTML_ERROR_NOT_SUPPORTED;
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
    if (id == MetricId::kMemoryFree && used_done)
      out.observation_time_ns = used_time;
    if (id == MetricId::kPciBusId || id == MetricId::kPcieLinkGeneration ||
        id == MetricId::kPcieLinkWidth)
      out.observation_time_ns = pci_time;
    if (rc == MTML_SUCCESS) {
      if (id == MetricId::kComputeUtilizationRatio && !ValidPercent(u)) {
        out.status = MetricStatus::kQueryFailed;
        return;
      }
      if ((id == MetricId::kPcieLinkGeneration && u == 0) ||
          (id == MetricId::kPcieLinkWidth && (u == 0 || u > 32))) {
        out.status = MetricStatus::kQueryFailed;
        return;
      }
      if (id == MetricId::kDeviceName || id == MetricId::kDeviceUuid ||
          id == MetricId::kPciBusId) {
        out.type = ValueType::kString;
        std::snprintf(out.string_value, sizeof(out.string_value), "%s", str);
      } else if (id == MetricId::kPowerUsage ||
                 id == MetricId::kComputeUtilizationRatio) {
        out.type = ValueType::kDouble;
        out.double_value =
            id == MetricId::kPowerUsage ? u / 1000.0 : PercentRatio(u);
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
  });
}

}  // namespace infini::rt::telemetry::detail
