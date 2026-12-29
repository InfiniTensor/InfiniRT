#include "capabilities.h"
#include "common.h"
#include "pcie_capacity.h"
#include "telemetry_backend.h"
// clang-format off
#include <cnrt.h>
#include <cndev.h>
// clang-format on
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>

namespace infini::rt::telemetry::detail {
namespace {
MetricStatus Status(cndevRet_t rc) {
  if (rc == CNDEV_SUCCESS) return MetricStatus::kSuccess;
  if (rc == CNDEV_ERROR_NOT_SUPPORTED) return MetricStatus::kNotSupported;
  if (rc == CNDEV_ERROR_NO_PERMISSION) return MetricStatus::kPermissionDenied;
  return MetricStatus::kQueryFailed;
}
struct Cndev {
  void* so{};
  MetricStatus status{MetricStatus::kLibraryUnavailable};
  int error{};
  std::mutex mutex;
  decltype(&cndevGetDeviceHandleByPciBusId) handle{};
  decltype(&cndevGetPCIeInfoV2) pci{};
  decltype(&cndevGetUUID) uuid{};
#ifdef INFINI_RT_CNDEV_HAS_MIM
  decltype(&cndevGetMimMode) mim{};
#endif
#ifdef INFINI_RT_CNDEV_HAS_SMLU
  decltype(&cndevGetSMLUMode) smlu{};
#endif
#ifdef INFINI_RT_CNDEV_HAS_NAME
  decltype(&cndevGetCardNameStringByDevId) name{};
#endif
#ifdef INFINI_RT_CNDEV_HAS_MEMORY
  decltype(&cndevGetMemoryUsageV2) memory{};
#endif
#ifdef INFINI_RT_CNDEV_HAS_UTIL
  decltype(&cndevGetDeviceUtilizationInfo) util{};
#endif
#ifdef INFINI_RT_CNDEV_HAS_POWER
  decltype(&cndevGetDevicePowerInfo) power{};
#endif
#ifdef INFINI_RT_CNDEV_HAS_TEMP
  decltype(&cndevGetTemperatureInfo) temp{};
#endif
#ifdef INFINI_RT_CNDEV_HAS_CLOCK
  decltype(&cndevGetFrequencyInfo) clock{};
#endif
#ifdef INFINI_RT_CNDEV_HAS_LINK
  decltype(&cndevGetCurrentPCIInfo) link{};
#endif
  Cndev() {
    so = dlopen("libcndev.so", RTLD_NOW | RTLD_LOCAL);
    if (!so) return;
#define LOAD(member, name) member = Symbol<decltype(member)>(so, #name)
    auto init = Symbol<decltype(&cndevInit)>(so, "cndevInit");
    LOAD(handle, cndevGetDeviceHandleByPciBusId);
    LOAD(pci, cndevGetPCIeInfoV2);
    LOAD(uuid, cndevGetUUID);
#ifdef INFINI_RT_CNDEV_HAS_MIM
    LOAD(mim, cndevGetMimMode);
#endif
#ifdef INFINI_RT_CNDEV_HAS_SMLU
    LOAD(smlu, cndevGetSMLUMode);
#endif
#ifdef INFINI_RT_CNDEV_HAS_NAME
    LOAD(name, cndevGetCardNameStringByDevId);
#endif
#ifdef INFINI_RT_CNDEV_HAS_MEMORY
    LOAD(memory, cndevGetMemoryUsageV2);
#endif
#ifdef INFINI_RT_CNDEV_HAS_UTIL
    LOAD(util, cndevGetDeviceUtilizationInfo);
#endif
#ifdef INFINI_RT_CNDEV_HAS_POWER
    LOAD(power, cndevGetDevicePowerInfo);
#endif
#ifdef INFINI_RT_CNDEV_HAS_TEMP
    LOAD(temp, cndevGetTemperatureInfo);
#endif
#ifdef INFINI_RT_CNDEV_HAS_CLOCK
    LOAD(clock, cndevGetFrequencyInfo);
#endif
#ifdef INFINI_RT_CNDEV_HAS_LINK
    LOAD(link, cndevGetCurrentPCIInfo);
#endif
#undef LOAD
    if (!init || !handle || !pci || !uuid) return;
    auto rc = init(0);
    error = static_cast<int>(rc);
    status = Status(rc);
  }
};
Cndev& Library() {
  static Cndev* lib = new Cndev;
  return *lib;
}
bool ParseBus(const char* text, unsigned* domain, unsigned* bus, unsigned* dev,
              unsigned* function) {
  char extra;
  return std::sscanf(text, "%x:%x:%x.%x%c", domain, bus, dev, function,
                     &extra) == 4 &&
         *domain <= 0xffff && *bus <= 255 && *dev <= 31 && *function <= 7;
}
// CNRT's 16 bytes and CNDev's 36-character UUID must identify the same device.
bool SameUuid(const char* text, const char* bytes) {
  if (std::strncmp(text, "MLU-", 4) == 0) text += 4;
  if (std::strlen(text) != 36) return false;
  unsigned parsed[16];
  int n = 0;
  for (int i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) {
      if (text[n++] != '-') return false;
    }
    unsigned x = 0;
    for (int j = 0; j < 2; ++j) {
      const char c = text[n++];
      if (!c) return false;
      const int v = c >= '0' && c <= '9'   ? c - '0'
                    : c >= 'a' && c <= 'f' ? c - 'a' + 10
                    : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                           : -1;
      if (v < 0) return false;
      x = x * 16 + static_cast<unsigned>(v);
    }
    parsed[i] = x;
  }
  if (text[n]) return false;
  bool nonzero = false;
  for (int i = 0; i < 16; ++i) {
    if (parsed[i] != static_cast<unsigned char>(bytes[i])) return false;
    nonzero |= parsed[i] != 0;
  }
  return nonzero;
}
}  // namespace

QueryStatus QueryCambricon(const Device& device, const MetricRequest* requests,
                           std::size_t count, MetricResult* results) {
  bool wanted = false;
  for (std::size_t i = 0; i < count; ++i)
    wanted |= VendorCandidate(Device::Type::kCambricon, requests[i].id);
  if (!wanted) return QueryStatus::kSuccess;
  unsigned runtime_count = 0;
  if (cnrtGetDeviceCount(&runtime_count) != cnrtSuccess)
    return QueryStatus::kError;
  if (static_cast<unsigned>(device.index()) >= runtime_count)
    return QueryStatus::kInvalidDevice;
  auto& lib = Library();
  std::lock_guard<std::mutex> lock(lib.mutex);
  auto fail = [&](MetricStatus status, int error) {
    for (std::size_t i = 0; i < count; ++i)
      if (VendorCandidate(Device::Type::kCambricon, requests[i].id)) {
        results[i].status = status;
        results[i].backend_error = error;
      }
  };
  if (lib.status != MetricStatus::kSuccess) {
    fail(lib.status, lib.error);
    return QueryStatus::kSuccess;
  }
  char bus[32]{};
  unsigned d, b, dev, f;
  cnrtDeviceProp_t prop{};
  if (cnrtDeviceGetPCIBusId(bus, sizeof(bus), device.index()) != cnrtSuccess ||
      !ParseBus(bus, &d, &b, &dev, &f) ||
      cnrtGetDeviceProperties(&prop, device.index()) != cnrtSuccess) {
    fail(MetricStatus::kDeviceUnmappable, 0);
    return QueryStatus::kSuccess;
  }
  for (unsigned i = 0; i < runtime_count; ++i)
    if (i != static_cast<unsigned>(device.index())) {
      char peer[32]{};
      unsigned pd, pb, pv, pf;
      if (cnrtDeviceGetPCIBusId(peer, sizeof(peer), static_cast<int>(i)) !=
              cnrtSuccess ||
          !ParseBus(peer, &pd, &pb, &pv, &pf) ||
          (pd == d && pb == b && pv == dev && pf == f)) {
        fail(MetricStatus::kDeviceUnmappable, 0);
        return QueryStatus::kSuccess;
      }
    }
  cndevDevice_t handle{};
  cndevPCIeInfoV2_t pci{};
  cndevUUID_t uuid{};
  uuid.version = CNDEV_VERSION_1;
  auto rc = lib.handle(bus, &handle);
  if (rc == CNDEV_SUCCESS) rc = lib.pci(&pci, handle);
  if (rc == CNDEV_SUCCESS) rc = lib.uuid(&uuid, handle);
  if (rc != CNDEV_SUCCESS || pci.domain != d || pci.bus != b ||
      pci.device != dev || pci.function != f ||
      !std::memchr(uuid.uuid, 0, sizeof(uuid.uuid)) ||
      !SameUuid(reinterpret_cast<const char*>(uuid.uuid), prop.uuid.uuid)) {
    fail(MetricStatus::kDeviceUnmappable, static_cast<int>(rc));
    return QueryStatus::kSuccess;
  }
#ifdef INFINI_RT_CNDEV_HAS_MIM
  if (lib.mim) {
    cndevMimMode_t mode{};
    mode.version = CNDEV_VERSION_1;
    rc = lib.mim(&mode, handle);
    if ((rc == CNDEV_SUCCESS && mode.mimMode != CNDEV_FEATURE_DISABLED) ||
        (rc != CNDEV_SUCCESS && rc != CNDEV_ERROR_NOT_SUPPORTED)) {
      fail(rc == CNDEV_SUCCESS ? MetricStatus::kDeviceUnmappable : Status(rc),
           static_cast<int>(rc));
      return QueryStatus::kSuccess;
    }
  }
#endif
#ifdef INFINI_RT_CNDEV_HAS_SMLU
  if (lib.smlu) {
    cndevSMLUMode_t mode{};
    mode.version = CNDEV_VERSION_1;
    rc = lib.smlu(&mode, handle);
    if ((rc == CNDEV_SUCCESS && mode.smluMode != CNDEV_FEATURE_DISABLED) ||
        (rc != CNDEV_SUCCESS && rc != CNDEV_ERROR_NOT_SUPPORTED)) {
      fail(rc == CNDEV_SUCCESS ? MetricStatus::kDeviceUnmappable : Status(rc),
           static_cast<int>(rc));
      return QueryStatus::kSuccess;
    }
  }
#endif
  std::array<MetricResult, kMetricCacheSize> cache{};
  std::array<bool, kMetricCacheSize> done{};
#ifdef INFINI_RT_CNDEV_HAS_MEMORY
  bool mem_done = false;
  cndevMemoryInfoV2_t mem{};
  cndevRet_t mem_rc = CNDEV_ERROR_NOT_SUPPORTED;
  std::uint64_t mem_time = 0;
#endif
#ifdef INFINI_RT_CNDEV_HAS_POWER
  bool power_done = false;
  cndevDevicePowerInfo_t power{};
  cndevRet_t power_rc = CNDEV_ERROR_NOT_SUPPORTED;
  std::uint64_t power_time = 0;
#endif
#ifdef INFINI_RT_CNDEV_HAS_LINK
  bool link_done = false;
  cndevCurrentPCIInfo_t link{};
  link.version = CNDEV_VERSION_1;
  cndevRet_t link_rc = CNDEV_ERROR_NOT_SUPPORTED;
  std::uint64_t link_time = 0;
#endif
  for (std::size_t i = 0; i < count; ++i) {
    const auto id = requests[i].id;
    if (!VendorCandidate(Device::Type::kCambricon, id)) continue;
    const auto n = static_cast<std::size_t>(id);
    if (n >= cache.size()) continue;
    auto& out = cache[n];
    if (done[n]) {
      results[i] = out;
      continue;
    }
    done[n] = true;
    out.id = id;
    out.status = MetricStatus::kNotSupported;
    auto set = [&](cndevRet_t value, std::uint64_t time) {
      out.status = Status(value);
      out.backend_error = static_cast<int>(value);
      out.observation_time_ns = time;
    };
    if (id == MetricId::kPciBusId || id == MetricId::kDeviceUuid) {
      out.status = MetricStatus::kSuccess;
      out.type = ValueType::kString;
      out.observation_time_ns = Now();
      std::snprintf(out.string_value, sizeof(out.string_value), "%s",
                    id == MetricId::kPciBusId
                        ? bus
                        : reinterpret_cast<const char*>(uuid.uuid));
    }
#ifdef INFINI_RT_CNDEV_HAS_NAME
    else if (id == MetricId::kDeviceName && lib.name) {
      const char* name = lib.name(handle);
      out.observation_time_ns = Now();
      if (name && *name) {
        std::snprintf(out.string_value, sizeof(out.string_value), "%s", name);
        out.type = ValueType::kString;
        out.status = MetricStatus::kSuccess;
      } else
        out.status = MetricStatus::kQueryFailed;
    }
#endif
#ifdef INFINI_RT_CNDEV_HAS_MEMORY
    else if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
             id == MetricId::kMemoryUsedRatio) {
      if (!mem_done) {
        mem_done = true;
        if (lib.memory) {
          mem_rc = lib.memory(&mem, handle);
          mem_time = Now();
        }
      }
      set(mem_rc, mem_time);
      if (out.status == MetricStatus::kSuccess) {
        constexpr std::uint64_t unit = 1024ULL * 1024;
        if (mem.physicalMemoryTotal <= 0 || mem.physicalMemoryUsed < 0 ||
            mem.physicalMemoryUsed > mem.physicalMemoryTotal ||
            static_cast<std::uint64_t>(mem.physicalMemoryTotal) >
                std::numeric_limits<std::uint64_t>::max() / unit)
          out.status = MetricStatus::kQueryFailed;
        else if (id == MetricId::kMemoryUsedRatio) {
          out.type = ValueType::kDouble;
          out.double_value = static_cast<double>(mem.physicalMemoryUsed) /
                             mem.physicalMemoryTotal;
        } else {
          out.type = ValueType::kUint64;
          out.uint64_value =
              static_cast<std::uint64_t>(id == MetricId::kMemoryTotal
                                             ? mem.physicalMemoryTotal
                                             : mem.physicalMemoryTotal -
                                                   mem.physicalMemoryUsed) *
              unit;
        }
      }
    }
#endif
#ifdef INFINI_RT_CNDEV_HAS_UTIL
    else if (id == MetricId::kComputeUtilizationRatio && lib.util) {
      cndevUtilizationInfo_t u{};
      u.version = CNDEV_VERSION_1;
      rc = lib.util(&u, handle);
      set(rc, Now());
      if (rc == CNDEV_SUCCESS) {
        if (u.averageCoreUtilization < 0 ||
            !ValidPercent(u.averageCoreUtilization))
          out.status = MetricStatus::kQueryFailed;
        else {
          out.type = ValueType::kDouble;
          out.double_value = PercentRatio(u.averageCoreUtilization);
        }
      }
    }
#endif
#ifdef INFINI_RT_CNDEV_HAS_POWER
    else if (id == MetricId::kPowerUsage || id == MetricId::kPowerLimit) {
      if (!power_done) {
        power_done = true;
        if (lib.power) {
          power_rc = lib.power(&power, handle);
          power_time = Now();
        }
      }
      set(power_rc, power_time);
      int value = id == MetricId::kPowerUsage ? power.usage : power.cap;
      if (power_rc == CNDEV_SUCCESS) {
        if (value < 0)
          out.status = MetricStatus::kQueryFailed;
        else {
          out.type = ValueType::kDouble;
          out.double_value = value;
        }
      }
    }
#endif
#ifdef INFINI_RT_CNDEV_HAS_TEMP
    else if (id == MetricId::kChipTemperature && lib.temp) {
      cndevTemperatureInfo_t t{};
      t.version = CNDEV_VERSION_1;
      rc = lib.temp(&t, handle);
      set(rc, Now());
      if (rc == CNDEV_SUCCESS) {
        if (t.chip < 0)
          out.status = MetricStatus::kQueryFailed;
        else {
          out.type = ValueType::kUint64;
          out.uint64_value = t.chip;
        }
      }
    }
#endif
#ifdef INFINI_RT_CNDEV_HAS_CLOCK
    else if (id == MetricId::kCoreClock && lib.clock) {
      cndevFrequencyInfo_t c{};
      c.version = CNDEV_VERSION_1;
      rc = lib.clock(&c, handle);
      set(rc, Now());
      if (rc == CNDEV_SUCCESS) {
        if (c.boardFreq <= 0)
          out.status = MetricStatus::kQueryFailed;
        else {
          out.type = ValueType::kUint64;
          out.uint64_value = c.boardFreq;
        }
      }
    }
#endif
#ifdef INFINI_RT_CNDEV_HAS_LINK
    else if (id == MetricId::kPcieLinkGeneration ||
             id == MetricId::kPcieLinkWidth ||
             id == MetricId::kPcieLinkPayloadCapacity) {
      if (!link_done) {
        link_done = true;
        if (lib.link) {
          link_rc = lib.link(&link, handle);
          link_time = Now();
        }
      }
      set(link_rc, link_time);
      if (link_rc == CNDEV_SUCCESS) {
        std::uint64_t capacity = 0;
        if (link.currentSpeed <= 0 || link.currentWidth <= 0 ||
            !PcieCapacity(link.currentSpeed, link.currentWidth, &capacity))
          out.status = MetricStatus::kNotSupported;
        else {
          out.type = ValueType::kUint64;
          out.uint64_value =
              id == MetricId::kPcieLinkGeneration ? link.currentSpeed
              : id == MetricId::kPcieLinkWidth    ? link.currentWidth
                                                  : capacity;
        }
      }
    }
#endif
    results[i] = out;
  }
  return QueryStatus::kSuccess;
}
}  // namespace infini::rt::telemetry::detail
