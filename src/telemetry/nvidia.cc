#include "common.h"
#include "pcie_capacity.h"
#include "telemetry_backend.h"

// clang-format off
#include <cuda_runtime_api.h>
#include <nvml.h>
// clang-format on

#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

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

struct Mapping {
  MetricStatus status;
  nvmlDevice_t handle;
  int error;
  char bus[32];
  std::uint64_t bus_observation_time_ns;
};

struct Nvml {
  void* library = nullptr;
  decltype(&nvmlInit_v2) init = nullptr;
  decltype(&nvmlDeviceGetHandleByPciBusId_v2) handle = nullptr;
  decltype(&nvmlDeviceGetUUID) uuid = nullptr;
  decltype(&nvmlDeviceGetMigMode) mig_mode = nullptr;
  decltype(&nvmlDeviceGetName) name = nullptr;
  decltype(&nvmlDeviceGetMemoryInfo) memory = nullptr;
  decltype(&nvmlDeviceGetUtilizationRates) utilization = nullptr;
  decltype(&nvmlDeviceGetClockInfo) clock = nullptr;
  decltype(&nvmlDeviceGetCurrPcieLinkGeneration) pcie_generation = nullptr;
  decltype(&nvmlDeviceGetCurrPcieLinkWidth) pcie_width = nullptr;
  decltype(&nvmlDeviceGetPcieThroughput) pcie_throughput = nullptr;
  decltype(&nvmlDeviceGetPowerUsage) power = nullptr;
  decltype(&nvmlDeviceGetTemperature) temperature = nullptr;
  decltype(&nvmlDeviceGetPowerManagementLimit) power_limit = nullptr;
  MetricStatus ready = MetricStatus::kLibraryUnavailable;
  std::int32_t init_error = 0;
  std::mutex mutex;
  std::map<int, Mapping> handles;

  Nvml() {
    library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library) return;
#define LOAD(member, name) member = Symbol<decltype(member)>(library, name)
    LOAD(init, "nvmlInit_v2");
    LOAD(handle, "nvmlDeviceGetHandleByPciBusId_v2");
    LOAD(uuid, "nvmlDeviceGetUUID");
    LOAD(mig_mode, "nvmlDeviceGetMigMode");
    LOAD(name, "nvmlDeviceGetName");
    LOAD(memory, "nvmlDeviceGetMemoryInfo");
    LOAD(utilization, "nvmlDeviceGetUtilizationRates");
    LOAD(clock, "nvmlDeviceGetClockInfo");
    LOAD(pcie_generation, "nvmlDeviceGetCurrPcieLinkGeneration");
    LOAD(pcie_width, "nvmlDeviceGetCurrPcieLinkWidth");
    LOAD(pcie_throughput, "nvmlDeviceGetPcieThroughput");
    LOAD(power, "nvmlDeviceGetPowerUsage");
    LOAD(temperature, "nvmlDeviceGetTemperature");
    LOAD(power_limit, "nvmlDeviceGetPowerManagementLimit");
#undef LOAD
    if (!init || !handle || !uuid) return;
    const auto result = init();
    init_error = static_cast<std::int32_t>(result);
    ready = result == NVML_SUCCESS ? MetricStatus::kSuccess : Status(result);
  }
};

// Process lifetime by design: no destructor can race in-flight queries at exit.
// The OS releases the NVML reference and loader handle on process termination.
Nvml& Library() {
  static Nvml* instance = new Nvml;
  return *instance;
}

Mapping Map(Nvml& nvml, int index) {
  {
    std::lock_guard<std::mutex> lock(nvml.mutex);
    auto it = nvml.handles.find(index);
    if (it != nvml.handles.end()) return it->second;
  }
  Mapping result{MetricStatus::kQueryFailed, nullptr, 0, {}, 0};
  cudaDeviceProp properties{};
  auto error = cudaGetDeviceProperties(&properties, index);
  if (error != cudaSuccess) {
    result.error = static_cast<int>(error);
    return result;
  }
  error = cudaDeviceGetPCIBusId(result.bus, sizeof(result.bus), index);
  if (error != cudaSuccess) {
    result.error = static_cast<int>(error);
    return result;
  }
  result.bus_observation_time_ns = Now();
  nvmlDevice_t handle = nullptr;
  auto status = nvml.handle(result.bus, &handle);
  if (status != NVML_SUCCESS)
    return {Status(status), nullptr, static_cast<int>(status), {}, 0};
  // Conservatively refuse MIG-enabled devices, including when CUDA reports a
  // parent UUID. If MIG mode cannot be established, do not guess the scope.
  if (!nvml.mig_mode)
    return {MetricStatus::kDeviceUnmappable, nullptr, 0, {}, 0};
  unsigned int current = 0, pending = 0;
  status = nvml.mig_mode(handle, &current, &pending);
  // NVML documents NOT_SUPPORTED as the device not supporting MIG. A UUID
  // match is still required; all other errors retain their failure status.
  if (status != NVML_SUCCESS && status != NVML_ERROR_NOT_SUPPORTED)
    return {Status(status), nullptr, static_cast<int>(status), {}, 0};
  if (status == NVML_SUCCESS && current != 0)
    return {MetricStatus::kDeviceUnmappable, nullptr, 0, {}, 0};
  char uuid[128]{};
  status = nvml.uuid(handle, uuid, sizeof(uuid));
  if (status != NVML_SUCCESS)
    return {Status(status), nullptr, static_cast<int>(status), {}, 0};
  const auto* b = reinterpret_cast<const unsigned char*>(properties.uuid.bytes);
  char expected[64];
  std::snprintf(expected, sizeof(expected),
                "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%"
                "02x%02x%02x",
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9],
                b[10], b[11], b[12], b[13], b[14], b[15]);
  if (std::strcmp(uuid, expected) != 0)
    return {MetricStatus::kDeviceUnmappable, nullptr, 0, {}, 0};
  result.status = MetricStatus::kSuccess;
  result.handle = handle;
  {
    std::lock_guard<std::mutex> lock(nvml.mutex);
    return nvml.handles.emplace(index, result).first->second;
  }
}

class Batch {
 public:
  Batch(Nvml& nvml, const Mapping& mapping)
      : nvml_(nvml),
        device_(mapping.handle),
        bus_(mapping.bus),
        bus_observation_time_ns_(mapping.bus_observation_time_ns) {}
  MetricResult Get(MetricId id) {
    const auto n = static_cast<unsigned>(id);
    if (n == 0 || n >= done_.size()) {
      MetricResult result{};
      result.id = id;
      result.status = MetricStatus::kNotSupported;
      return result;
    }
    if (!done_[n]) Load(id);
    return results_[n];
  }

 private:
  void Set(MetricId id, nvmlReturn_t status, std::uint64_t time) {
    auto n = static_cast<unsigned>(id);
    done_[n] = true;
    results_[n].id = id;
    results_[n].status = Status(status);
    results_[n].backend_error = static_cast<int>(status);
    results_[n].observation_time_ns =
        status == NVML_ERROR_FUNCTION_NOT_FOUND ? 0 : time;
  }
  void Uint(MetricId id, std::uint64_t value) {
    auto& r = results_[static_cast<unsigned>(id)];
    if (r.status == MetricStatus::kSuccess) {
      r.type = ValueType::kUint64;
      r.uint64_value = value;
    }
  }
  void Double(MetricId id, double value) {
    auto& r = results_[static_cast<unsigned>(id)];
    if (r.status == MetricStatus::kSuccess) {
      r.type = ValueType::kDouble;
      r.double_value = value;
    }
  }
  void String(MetricId id, const char* value) {
    auto& r = results_[static_cast<unsigned>(id)];
    if (r.status == MetricStatus::kSuccess) {
      r.type = ValueType::kString;
      std::snprintf(r.string_value, sizeof(r.string_value), "%s", value);
    }
  }
  void Load(MetricId id) {
    if (id == MetricId::kPciBusId) {
      Set(id, NVML_SUCCESS, bus_observation_time_ns_);
      String(id, bus_);
      return;
    }
    if (id == MetricId::kPcieTxBandwidthRatio ||
        id == MetricId::kPcieRxBandwidthRatio) {
      const auto traffic = Get(id == MetricId::kPcieTxBandwidthRatio
                                   ? MetricId::kPcieTxThroughput
                                   : MetricId::kPcieRxThroughput);
      if (traffic.status != MetricStatus::kSuccess) {
        auto& out = results_[static_cast<unsigned>(id)];
        out = traffic;
        out.id = id;
        done_[static_cast<unsigned>(id)] = true;
        return;
      }
      const auto capacity = Get(MetricId::kPcieLinkPayloadCapacity);
      if (capacity.status != MetricStatus::kSuccess ||
          capacity.uint64_value == 0) {
        auto& out = results_[static_cast<unsigned>(id)];
        out = capacity;
        out.id = id;
        done_[static_cast<unsigned>(id)] = true;
        if (capacity.status == MetricStatus::kSuccess) {
          out.status = MetricStatus::kQueryFailed;
          out.type = ValueType::kNone;
        }
        return;
      }
      const auto time =
          traffic.observation_time_ns > capacity.observation_time_ns
              ? traffic.observation_time_ns
              : capacity.observation_time_ns;
      Set(id, NVML_SUCCESS, time);
      results_[static_cast<unsigned>(id)].sampling_window_ns =
          traffic.sampling_window_ns;
      Double(id, static_cast<double>(traffic.uint64_value) /
                     static_cast<double>(capacity.uint64_value));
      return;
    }
    if (id == MetricId::kPcieTxThroughput ||
        id == MetricId::kPcieRxThroughput) {
      unsigned int kb_per_second = 0;
      const auto status =
          nvml_.pcie_throughput
              ? nvml_.pcie_throughput(device_,
                                      id == MetricId::kPcieTxThroughput
                                          ? NVML_PCIE_UTIL_TX_BYTES
                                          : NVML_PCIE_UTIL_RX_BYTES,
                                      &kb_per_second)
              : NVML_ERROR_FUNCTION_NOT_FOUND;
      Set(id, status, Now());
      // NVML specifies KB/s. NVIDIA's monitoring sample uses 1000 KB/MB;
      // SI prefixes define one MB as 10^6 bytes.
      Uint(id, static_cast<std::uint64_t>(kb_per_second) * 1000ULL);
      if (status == NVML_SUCCESS)
        results_[static_cast<unsigned>(id)].sampling_window_ns = 20000000ULL;
      return;
    }
    if (id == MetricId::kPcieLinkPayloadCapacity) {
      auto gen = Get(MetricId::kPcieLinkGeneration);
      if (gen.status != MetricStatus::kSuccess) {
        auto& out = results_[static_cast<unsigned>(id)];
        out = gen;
        out.id = id;
        done_[static_cast<unsigned>(id)] = true;
        return;
      }
      auto width = Get(MetricId::kPcieLinkWidth);
      if (width.status != MetricStatus::kSuccess) {
        auto& out = results_[static_cast<unsigned>(id)];
        out = width;
        out.id = id;
        done_[static_cast<unsigned>(id)] = true;
        return;
      }
      auto time = gen.observation_time_ns > width.observation_time_ns
                      ? gen.observation_time_ns
                      : width.observation_time_ns;
      if (gen.uint64_value == 0 || width.uint64_value == 0 ||
          width.uint64_value > 32) {
        Set(id, NVML_ERROR_UNKNOWN, time);
        results_[static_cast<unsigned>(id)].backend_error = 0;
        return;
      }
      // Keep NVML's existing distinction between invalid values and a newer
      // unsupported generation while sharing the encoding calculation.
      if (gen.uint64_value > 5) {
        Set(id, NVML_ERROR_NOT_SUPPORTED, time);
        results_[static_cast<unsigned>(id)].backend_error = 0;
        return;
      }
      std::uint64_t capacity = 0;
      if (!PcieCapacity(static_cast<unsigned>(gen.uint64_value),
                        static_cast<unsigned>(width.uint64_value), &capacity)) {
        Set(id, NVML_ERROR_UNKNOWN, time);
        results_[static_cast<unsigned>(id)].backend_error = 0;
        return;
      }
      Set(id, NVML_SUCCESS, time);
      Uint(id, capacity);
      return;
    }
    if (id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree ||
        id == MetricId::kMemoryUsedRatio) {
      nvmlMemory_t mem{};
      auto s = nvml_.memory ? nvml_.memory(device_, &mem)
                            : NVML_ERROR_FUNCTION_NOT_FOUND;
      auto t = Now();
      for (auto key : {MetricId::kMemoryTotal, MetricId::kMemoryFree,
                       MetricId::kMemoryUsedRatio})
        Set(key, s, t);
      Uint(MetricId::kMemoryTotal, mem.total);
      Uint(MetricId::kMemoryFree, mem.free);
      if (s == NVML_SUCCESS && (mem.total == 0 || mem.free > mem.total)) {
        for (auto key : {MetricId::kMemoryTotal, MetricId::kMemoryFree,
                         MetricId::kMemoryUsedRatio}) {
          auto& result = results_[static_cast<unsigned>(key)];
          result.status = MetricStatus::kQueryFailed;
          result.type = ValueType::kNone;
        }
      } else
        Double(
            MetricId::kMemoryUsedRatio,
            mem.total ? double(mem.total - mem.free) / double(mem.total) : 0.0);
      return;
    }
    if (id == MetricId::kComputeUtilizationRatio ||
        id == MetricId::kMemoryUtilizationRatio) {
      nvmlUtilization_t util{};
      auto s = nvml_.utilization ? nvml_.utilization(device_, &util)
                                 : NVML_ERROR_FUNCTION_NOT_FOUND;
      auto t = Now();
      Set(MetricId::kComputeUtilizationRatio, s, t);
      Set(MetricId::kMemoryUtilizationRatio, s, t);
      if (s == NVML_SUCCESS && !ValidPercent(util.gpu)) {
        results_[static_cast<unsigned>(MetricId::kComputeUtilizationRatio)]
            .status = MetricStatus::kQueryFailed;
      }
      if (s == NVML_SUCCESS && !ValidPercent(util.memory)) {
        results_[static_cast<unsigned>(MetricId::kMemoryUtilizationRatio)]
            .status = MetricStatus::kQueryFailed;
      }
      Double(MetricId::kComputeUtilizationRatio, PercentRatio(util.gpu));
      Double(MetricId::kMemoryUtilizationRatio, PercentRatio(util.memory));
      return;
    }
    if (id == MetricId::kDeviceName || id == MetricId::kDeviceUuid) {
      char text[128]{};
      auto fn = id == MetricId::kDeviceName ? nvml_.name : nvml_.uuid;
      auto s =
          fn ? fn(device_, text, sizeof(text)) : NVML_ERROR_FUNCTION_NOT_FOUND;
      Set(id, s, Now());
      String(id, text);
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
    Set(id, s, Now());
    if (id == MetricId::kPowerUsage || id == MetricId::kPowerLimit)
      Double(id, value / 1000.0);
    else
      Uint(id, value);
  }
  Nvml& nvml_;
  nvmlDevice_t device_;
  const char* bus_;
  std::uint64_t bus_observation_time_ns_;
  static constexpr std::size_t kCacheSize = kMetricCacheSize;
  std::array<bool, kCacheSize> done_{};
  std::array<MetricResult, kCacheSize> results_{};
};
}  // namespace

QueryStatus QueryNvidia(const Device& device, const MetricRequest* requests,
                        std::size_t count, MetricResult* results) {
  bool known = false;
  for (std::size_t i = 0; i < count; ++i)
    known |= results[i].status == MetricStatus::kQueryFailed;
  if (!known) return QueryStatus::kSuccess;
  auto& nvml = Library();
  if (nvml.ready != MetricStatus::kSuccess) {
    for (std::size_t i = 0; i < count; ++i)
      if (results[i].status == MetricStatus::kQueryFailed) {
        results[i].status = nvml.ready;
        results[i].backend_error = nvml.init_error;
      }
    return QueryStatus::kSuccess;
  }
  auto mapping = Map(nvml, device.index());
  if (mapping.status != MetricStatus::kSuccess) {
    for (std::size_t i = 0; i < count; ++i)
      if (results[i].status == MetricStatus::kQueryFailed) {
        results[i].status = mapping.status;
        results[i].backend_error = mapping.error;
      }
    return QueryStatus::kSuccess;
  }
  Batch batch(nvml, mapping);
  for (std::size_t i = 0; i < count; ++i)
    if (results[i].status == MetricStatus::kQueryFailed)
      results[i] = batch.Get(requests[i].id);
  return QueryStatus::kSuccess;
}
}  // namespace infini::rt::telemetry::detail
