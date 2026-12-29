#include "capabilities.h"
#include "common.h"
#include "telemetry_backend.h"

// clang-format off
#include <cuda_runtime_api.h>
#include <hgml.h>
// clang-format on

#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

namespace infini::rt::telemetry::detail {
namespace {
// Resolve the symbol named by the SDK header, including any version macro.
#define INFINI_RT_STRINGIFY_IMPL(x) #x
#define INFINI_RT_STRINGIFY(x) INFINI_RT_STRINGIFY_IMPL(x)
#define INFINI_RT_LOAD(member, fn) \
  member = Symbol<decltype(member)>(so, INFINI_RT_STRINGIFY(fn))

MetricStatus Status(int rc) {
  if (rc == HGML_SUCCESS) return MetricStatus::kSuccess;
#ifdef INFINI_RT_HGML_HAS_ERROR_NOT_SUPPORTED
  if (rc == HGML_ERROR_NOT_SUPPORTED) return MetricStatus::kNotSupported;
#endif
#ifdef INFINI_RT_HGML_HAS_ERROR_NO_PERMISSION
  if (rc == HGML_ERROR_NO_PERMISSION) return MetricStatus::kPermissionDenied;
#endif
  return MetricStatus::kQueryFailed;
}

struct Mapping {
  MetricStatus status{MetricStatus::kDeviceUnmappable};
  int error{};
  hgmlDevice_t device{};
  char bus[32]{};
  std::uint64_t time{};
  std::shared_ptr<std::mutex> query_mutex;
};

struct Hgml {
  void* so{};
  MetricStatus status{MetricStatus::kLibraryUnavailable};
  int error{};
  decltype(&hgmlInit) init{};
  decltype(&hgmlDeviceGetCount) count{};
  decltype(&hgmlDeviceGetHandleByIndex) handle{};
  decltype(&hgmlDeviceGetPciInfo) pci{};
#ifdef INFINI_RT_HGML_HAS_NAME
  decltype(&hgmlDeviceGetName) name{};
#endif
#ifdef INFINI_RT_HGML_HAS_MEMORY
  decltype(&hgmlDeviceGetMemoryInfo) memory{};
#endif
#ifdef INFINI_RT_HGML_HAS_UTILIZATION
  decltype(&hgmlDeviceGetUtilizationRates) utilization{};
#endif
#ifdef INFINI_RT_HGML_HAS_CLOCK
  decltype(&hgmlDeviceGetClockInfo) clock{};
#endif
#ifdef INFINI_RT_HGML_HAS_POWER
  decltype(&hgmlDeviceGetPowerUsage) power{};
#endif
#ifdef INFINI_RT_HGML_HAS_TEMPERATURE
  decltype(&hgmlDeviceGetTemperature) temperature{};
#endif
  std::mutex mutex;
  std::map<int, Mapping> devices;

  Hgml() {
    so = dlopen("libhgml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!so) so = dlopen("libhgml.so", RTLD_NOW | RTLD_LOCAL);
    if (!so) return;
    INFINI_RT_LOAD(init, hgmlInit);
    INFINI_RT_LOAD(count, hgmlDeviceGetCount);
    INFINI_RT_LOAD(handle, hgmlDeviceGetHandleByIndex);
    INFINI_RT_LOAD(pci, hgmlDeviceGetPciInfo);
#ifdef INFINI_RT_HGML_HAS_NAME
    INFINI_RT_LOAD(name, hgmlDeviceGetName);
#endif
#ifdef INFINI_RT_HGML_HAS_MEMORY
    INFINI_RT_LOAD(memory, hgmlDeviceGetMemoryInfo);
#endif
#ifdef INFINI_RT_HGML_HAS_UTILIZATION
    INFINI_RT_LOAD(utilization, hgmlDeviceGetUtilizationRates);
#endif
#ifdef INFINI_RT_HGML_HAS_CLOCK
    INFINI_RT_LOAD(clock, hgmlDeviceGetClockInfo);
#endif
#ifdef INFINI_RT_HGML_HAS_POWER
    INFINI_RT_LOAD(power, hgmlDeviceGetPowerUsage);
#endif
#ifdef INFINI_RT_HGML_HAS_TEMPERATURE
    INFINI_RT_LOAD(temperature, hgmlDeviceGetTemperature);
#endif
    if (!init || !count || !handle || !pci) return;
    const auto rc = init();
    error = static_cast<int>(rc);
    status = Status(static_cast<int>(rc));
  }
};
#undef INFINI_RT_LOAD
#undef INFINI_RT_STRINGIFY
#undef INFINI_RT_STRINGIFY_IMPL

// Process lifetime avoids shutdown racing with an in-flight query.
Hgml& Library() {
  static Hgml* instance = new Hgml;
  return *instance;
}

bool ParseBus(const char* text, std::uint64_t* result) {
  unsigned domain, bus, device, function;
  char extra;
  if (std::sscanf(text, "%x:%x:%x.%x%c", &domain, &bus, &device, &function,
                  &extra) != 4 ||
      bus > 255 || device > 31 || function > 7)
    return false;
  *result = (std::uint64_t{domain} << 32) | (std::uint64_t{bus} << 8) |
            (device << 3) | function;
  return true;
}

Mapping Map(Hgml& lib, int ordinal, int runtime_count) {
  std::lock_guard<std::mutex> lock(lib.mutex);
  const auto cached = lib.devices.find(ordinal);
  if (cached != lib.devices.end()) return cached->second;
  Mapping map;
  auto cuda = cudaDeviceGetPCIBusId(map.bus, sizeof(map.bus), ordinal);
  if (cuda != cudaSuccess) {
    map.error = static_cast<int>(cuda);
    return map;
  }
  std::uint64_t expected{};
  if (!ParseBus(map.bus, &expected)) return map;
  // A shared BDF or an unreadable peer makes the mapping ambiguous.
  for (int i = 0; i < runtime_count; ++i) {
    if (i == ordinal) continue;
    char bus[32]{};
    std::uint64_t id{};
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), i) != cudaSuccess ||
        !ParseBus(bus, &id) || id == expected)
      return map;
  }
  unsigned count = 0;
  auto rc = lib.count(&count);
  if (rc != HGML_SUCCESS) {
    map.status = Status(static_cast<int>(rc));
    map.error = static_cast<int>(rc);
    return map;
  }
  unsigned matches = 0;
  for (unsigned i = 0; i < count; ++i) {
    hgmlDevice_t device{};
    hgmlPciInfo_t pci{};
    rc = lib.handle(i, &device);
    if (rc == HGML_SUCCESS) rc = lib.pci(device, &pci);
    if (rc != HGML_SUCCESS) {
      map.status = Status(static_cast<int>(rc));
      map.error = static_cast<int>(rc);
      return map;
    }
    // Do not trust a malformed or unterminated vendor bus ID.
    if (!std::memchr(pci.busId, '\0', sizeof(pci.busId))) return map;
    std::uint64_t id{};
    if (!ParseBus(pci.busId, &id)) return map;
    if (id == expected) {
      if (++matches != 1) return map;
      map.device = device;
    }
  }
  if (matches != 1) return map;
  map.status = MetricStatus::kSuccess;
  map.time = Now();
  map.query_mutex = std::make_shared<std::mutex>();
  lib.devices.emplace(ordinal, map);
  return map;
}
bool Supported(MetricId id) {
  return VendorCandidate(Device::Type::kThead, id);
}
}  // namespace

QueryStatus QueryThead(const Device& device, const MetricRequest* requests,
                       std::size_t count, MetricResult* results) {
  int runtime_count = 0;
  if (cudaGetDeviceCount(&runtime_count) != cudaSuccess)
    return QueryStatus::kError;
  if (device.index() >= runtime_count) return QueryStatus::kInvalidDevice;
#ifndef INFINI_RT_THEAD_ASSUME_WHOLE
  // HGML may describe a parent card while the Runtime exposes a partition.
  // When the whole-device assumption is disabled, refuse the mapping.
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
  for (std::size_t i = 0; i < count; ++i) {
    const auto id = requests[i].id;
    if (!Supported(id)) continue;
    const auto index = static_cast<std::size_t>(id);
    auto& out = cache[index];
    if (done[index]) {
      results[i] = out;
      continue;
    }
    done[index] = true;
    out.id = id;
    out.status = MetricStatus::kNotSupported;
    auto call = [&](auto fn, auto... args) {
      if (!fn) return false;
      const auto rc = fn(args...);
      out.observation_time_ns = Now();
      out.backend_error = static_cast<int>(rc);
      out.status = Status(static_cast<int>(rc));
      return rc == HGML_SUCCESS;
    };
    if (id == MetricId::kPciBusId) {
      std::snprintf(out.string_value, sizeof(out.string_value), "%s", map.bus);
      out.type = ValueType::kString;
      out.status = MetricStatus::kSuccess;
      out.observation_time_ns = map.time;
#ifdef INFINI_RT_HGML_HAS_NAME
    } else if (id == MetricId::kDeviceName) {
      if (call(lib.name, map.device, out.string_value,
               static_cast<unsigned>(sizeof(out.string_value))))
        out.type = ValueType::kString;
      out.string_value[sizeof(out.string_value) - 1] = '\0';
#endif
#ifdef INFINI_RT_HGML_HAS_MEMORY
    } else if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
               id == MetricId::kMemoryUsedRatio) {
      hgmlMemory_t mem{};
      if (call(lib.memory, map.device, &mem)) {
        if (!mem.total || mem.free > mem.total)
          out.status = MetricStatus::kQueryFailed;
        else if (id == MetricId::kMemoryUsedRatio) {
          out.type = ValueType::kDouble;
          out.double_value = double(mem.total - mem.free) / mem.total;
        } else {
          out.type = ValueType::kUint64;
          out.uint64_value =
              id == MetricId::kMemoryTotal ? mem.total : mem.free;
        }
      }
#endif
#ifdef INFINI_RT_HGML_HAS_UTILIZATION
    } else if (id == MetricId::kComputeUtilizationRatio ||
               id == MetricId::kMemoryUtilizationRatio) {
      hgmlUtilization_t util{};
      if (call(lib.utilization, map.device, &util)) {
        const auto value =
            id == MetricId::kComputeUtilizationRatio ? util.gpu : util.memory;
        if (!ValidPercent(value))
          out.status = MetricStatus::kQueryFailed;
        else {
          out.type = ValueType::kDouble;
          out.double_value = PercentRatio(value);
        }
      }
#endif
#ifdef INFINI_RT_HGML_HAS_CLOCK
    } else if (id == MetricId::kCoreClock || id == MetricId::kMemoryClock) {
      unsigned value = 0;
      if (call(lib.clock, map.device,
               id == MetricId::kCoreClock ? HGML_CLOCK_SM : HGML_CLOCK_MEM,
               &value)) {
        out.type = ValueType::kUint64;
        out.uint64_value = value;
      }
#endif
#ifdef INFINI_RT_HGML_HAS_POWER
    } else if (id == MetricId::kPowerUsage) {
      unsigned value = 0;
      if (call(lib.power, map.device, &value)) {
        out.type = ValueType::kDouble;
        out.double_value = value / 1000.0;
      }
#endif
#ifdef INFINI_RT_HGML_HAS_TEMPERATURE
    } else if (id == MetricId::kChipTemperature) {
      unsigned value = 0;
      if (call(lib.temperature, map.device, HGML_TEMPERATURE_GPU, &value)) {
        out.type = ValueType::kUint64;
        out.uint64_value = value;
      }
#endif
    }
    results[i] = out;
  }
  return QueryStatus::kSuccess;
}
}  // namespace infini::rt::telemetry::detail
