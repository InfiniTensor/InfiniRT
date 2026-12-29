#include "common.h"
#include "telemetry_backend.h"

// clang-format off
#include <acl/acl.h>
#include <dcmi_interface_api.h>
// clang-format on

#include <infini/rt.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace infini::rt::telemetry::detail {
namespace {
struct Dcmi {
  void* library = nullptr;
  decltype(&aclrtGetLogicDevIdByUserDevId) acl_logic = nullptr;
  decltype(&dcmi_get_card_id_device_id_from_logicid) by_logic = nullptr;
  decltype(&dcmi_get_device_logic_id) logic_id = nullptr;
  decltype(&dcmi_get_device_temperature) temperature = nullptr;
  decltype(&dcmi_get_device_power_info) power = nullptr;
#ifdef INFINI_RT_DCMI_HAS_UTILIZATION
  decltype(&dcmi_get_device_utilization_rate) utilization = nullptr;
#endif
#ifdef INFINI_RT_DCMI_HAS_FREQUENCY
  decltype(&dcmi_get_device_frequency) frequency = nullptr;
#endif
#ifdef INFINI_RT_DCMI_HAS_HBM
  decltype(&dcmi_get_device_hbm_info) hbm = nullptr;
#endif
#ifdef INFINI_RT_DCMI_HAS_CHIP_INFO
  decltype(&dcmi_get_device_chip_info) chip = nullptr;
#endif
#ifdef INFINI_RT_DCMI_HAS_PCIE_INFO
  decltype(&dcmi_get_device_pcie_info_v2) pcie = nullptr;
#endif
  MetricStatus status = MetricStatus::kLibraryUnavailable;
  int error = 0;
  Dcmi() {
    acl_logic = Symbol<decltype(acl_logic)>(RTLD_DEFAULT,
                                            "aclrtGetLogicDevIdByUserDevId");
    library = dlopen("libdcmi.so", RTLD_NOW | RTLD_LOCAL);
    if (!library) return;
    auto init = Symbol<decltype(&dcmi_init)>(library, "dcmi_init");
    by_logic = Symbol<decltype(by_logic)>(
        library, "dcmi_get_card_id_device_id_from_logicid");
    logic_id = Symbol<decltype(logic_id)>(library, "dcmi_get_device_logic_id");
    temperature =
        Symbol<decltype(temperature)>(library, "dcmi_get_device_temperature");
    power = Symbol<decltype(power)>(library, "dcmi_get_device_power_info");
#ifdef INFINI_RT_DCMI_HAS_UTILIZATION
    utilization = Symbol<decltype(utilization)>(
        library, "dcmi_get_device_utilization_rate");
#endif
#ifdef INFINI_RT_DCMI_HAS_FREQUENCY
    frequency =
        Symbol<decltype(frequency)>(library, "dcmi_get_device_frequency");
#endif
#ifdef INFINI_RT_DCMI_HAS_HBM
    hbm = Symbol<decltype(hbm)>(library, "dcmi_get_device_hbm_info");
#endif
#ifdef INFINI_RT_DCMI_HAS_CHIP_INFO
    chip = Symbol<decltype(chip)>(library, "dcmi_get_device_chip_info");
#endif
#ifdef INFINI_RT_DCMI_HAS_PCIE_INFO
    pcie = Symbol<decltype(pcie)>(library, "dcmi_get_device_pcie_info_v2");
#endif
    if (!init) return;
    error = init();
    status = error == 0 ? MetricStatus::kSuccess : MetricStatus::kQueryFailed;
  }
};
// Match the NVIDIA adapter's process lifetime: no teardown can race a Query.
Dcmi& Library() {
  static Dcmi* value = new Dcmi;
  return *value;
}
void Fail(MetricResult* results, std::size_t count, MetricStatus status,
          int error) {
  for (std::size_t i = 0; i < count; ++i)
    if (results[i].status == MetricStatus::kQueryFailed) {
      results[i].status = status;
      results[i].backend_error = error;
    }
}
}  // namespace

QueryStatus QueryAscend(const Device& device, const MetricRequest* requests,
                        std::size_t count, MetricResult* results) {
  bool requested = false;
  for (std::size_t i = 0; i < count; ++i)
    requested |= results[i].status == MetricStatus::kQueryFailed;
  if (!requested) return QueryStatus::kSuccess;
  int device_count = 0;
  if (runtime::GetDeviceCount(Device::Type::kAscend, &device_count) !=
      runtime::kSuccess)
    return QueryStatus::kError;
  if (device.index() >= device_count) return QueryStatus::kInvalidDevice;
  auto& dcmi = Library();
  if (dcmi.status != MetricStatus::kSuccess) {
    Fail(results, count, dcmi.status, dcmi.error);
    return QueryStatus::kSuccess;
  }
  if (!dcmi.acl_logic || !dcmi.by_logic || !dcmi.logic_id) {
    Fail(results, count, MetricStatus::kDeviceUnmappable, 0);
    return QueryStatus::kSuccess;
  }
  std::int32_t logic = -1;
  auto acl_status = dcmi.acl_logic(device.index(), &logic);
  if (acl_status != ACL_SUCCESS || logic < 0) {
    Fail(results, count, MetricStatus::kDeviceUnmappable,
         static_cast<int>(acl_status));
    return QueryStatus::kSuccess;
  }
  int card = -1, chip = -1, verified_logic = -1;
  auto rc = dcmi.by_logic(&card, &chip, static_cast<unsigned>(logic));
  if (rc == 0 && card >= 0 && chip >= 0)
    rc = dcmi.logic_id(&verified_logic, card, chip);
  if (rc != 0 || card < 0 || chip < 0 || verified_logic != logic) {
    Fail(results, count, MetricStatus::kDeviceUnmappable, rc);
    return QueryStatus::kSuccess;
  }
#ifndef INFINI_RT_ASCEND_ASSUME_WHOLE
  // An ID round-trip alone does not distinguish a vNPU from its parent chip.
  Fail(results, count, MetricStatus::kDeviceUnmappable, 0);
  return QueryStatus::kSuccess;
#endif
  constexpr auto cache_size = kMetricCacheSize;
  std::array<bool, cache_size> done{};
  std::array<MetricResult, cache_size> values{};
#ifdef INFINI_RT_DCMI_HAS_HBM
  bool hbm_done = false;
  struct dcmi_hbm_info hbm{};
  int hbm_rc = 0;
  std::uint64_t hbm_time = 0;
#endif
  for (std::size_t i = 0; i < count; ++i) {
    if (results[i].status != MetricStatus::kQueryFailed) continue;
    const auto id = requests[i].id;
    const auto index = static_cast<std::size_t>(id);
    if (index >= cache_size) {
      results[i].status = MetricStatus::kNotSupported;
      continue;
    }
    auto& result = values[index];
    if (!done[index]) {
      done[index] = true;
      result.id = id;
      result.status = MetricStatus::kNotSupported;
      int status = 0;
      bool called = false;
      if (id == MetricId::kPowerUsage || id == MetricId::kChipTemperature) {
        const auto fn =
            id == MetricId::kPowerUsage ? dcmi.power : dcmi.temperature;
        if (fn) {
          int value = 0;
          called = true;
          status = fn(card, chip, &value);
          if (!status && value >= 0) {
            result.status = MetricStatus::kSuccess;
            if (id == MetricId::kPowerUsage) {
              result.type = ValueType::kDouble;
              result.double_value = value / 10.0;
            } else {
              result.type = ValueType::kUint64;
              result.uint64_value = static_cast<std::uint64_t>(value);
            }
          }
        }
      }
#ifdef INFINI_RT_DCMI_HAS_UTILIZATION
      else if ((id == MetricId::kComputeUtilizationRatio ||
                id == MetricId::kMemoryUsedRatio ||
                id == MetricId::kMemoryUtilizationRatio) &&
               dcmi.utilization) {
#ifndef INFINI_RT_ASCEND_HBM_BW
        if (id == MetricId::kMemoryUtilizationRatio) {
          result.status = MetricStatus::kDeviceUnmappable;
        } else
#endif
        {
          unsigned value = 0;
          called = true;
#ifdef DCMI_UTILIZATION_RATE_NPU
          constexpr int npu_type = DCMI_UTILIZATION_RATE_NPU;
#else
          constexpr int npu_type =
              13;  // Atlas A2 DCMI API: NPU overall utilization.
#endif
          // A2 DCMI defines type 6 as HBM capacity utilization and type 10 as
          // HBM bandwidth utilization. Their sampling windows are unspecified.
#ifdef DCMI_UTILIZATION_RATE_HBM
          constexpr int memory_type = DCMI_UTILIZATION_RATE_HBM;
#else
          constexpr int memory_type = 6;
#endif
#ifdef DCMI_UTILIZATION_RATE_HBM_BANDWIDTH
          constexpr int bandwidth_type = DCMI_UTILIZATION_RATE_HBM_BANDWIDTH;
#else
          constexpr int bandwidth_type = 10;
#endif
          const int type = id == MetricId::kComputeUtilizationRatio ? npu_type
                           : id == MetricId::kMemoryUsedRatio ? memory_type
                                                              : bandwidth_type;
          status = dcmi.utilization(card, chip, type, &value);
          if (!status && ValidPercent(value)) {
            result.status = MetricStatus::kSuccess;
            result.type = ValueType::kDouble;
            result.double_value = PercentRatio(value);
          }
        }
      }
#endif
#ifdef INFINI_RT_DCMI_HAS_FREQUENCY
      else if (id == MetricId::kCoreClock && dcmi.frequency) {
        unsigned value = 0;
        called = true;
        // DCMI documents type 7 as the current AI Core frequency in MHz.
        status = dcmi.frequency(card, chip, static_cast<enum dcmi_freq_type>(7),
                                &value);
        if (!status) {
          result.status = MetricStatus::kSuccess;
          result.type = ValueType::kUint64;
          result.uint64_value = value;
        }
      }
#endif
#ifdef INFINI_RT_DCMI_HAS_HBM
      else if ((id == MetricId::kMemoryClock
#ifdef INFINI_RT_DCMI_HAS_HBM_CAPACITY
                || id == MetricId::kMemoryTotal || id == MetricId::kMemoryFree
#endif
                ) &&
               dcmi.hbm) {
        if (!hbm_done) {
          hbm_done = true;
          hbm_rc = dcmi.hbm(card, chip, &hbm);
          hbm_time = Now();
        }
        called = true;
        status = hbm_rc;
        result.observation_time_ns = hbm_time;
        if (!status && id == MetricId::kMemoryClock) {
          result.status = MetricStatus::kSuccess;
          result.type = ValueType::kUint64;
          result.uint64_value = hbm.freq;
        }
#ifdef INFINI_RT_DCMI_HAS_HBM_CAPACITY
        else if (!status) {
          // DCMI calls these MB; interpret the capacity unit as 1024^2 bytes.
          constexpr std::uint64_t kBytesPerUnit = 1024ULL * 1024ULL;
          if (hbm.memory_size != 0 && hbm.memory_usage <= hbm.memory_size &&
              hbm.memory_size <=
                  std::numeric_limits<std::uint64_t>::max() / kBytesPerUnit) {
            const auto units = id == MetricId::kMemoryTotal
                                   ? hbm.memory_size
                                   : hbm.memory_size - hbm.memory_usage;
            result.status = MetricStatus::kSuccess;
            result.type = ValueType::kUint64;
            result.uint64_value =
                static_cast<std::uint64_t>(units) * kBytesPerUnit;
          }
        }
#endif
      }
#endif
#ifdef INFINI_RT_DCMI_HAS_CHIP_INFO
      else if (id == MetricId::kDeviceName && dcmi.chip) {
        struct dcmi_chip_info info{};
        called = true;
        status = dcmi.chip(card, chip, &info);
        if (!status) {
          std::size_t len = 0;
          while (len < sizeof(info.chip_name) && info.chip_name[len]) ++len;
          if (len > 0 && len < sizeof(info.chip_name) &&
              len < sizeof(result.string_value)) {
            result.status = MetricStatus::kSuccess;
            result.type = ValueType::kString;
            std::memcpy(result.string_value, info.chip_name, len);
          }
        }
      }
#endif
#ifdef INFINI_RT_DCMI_HAS_PCIE_INFO
      else if (id == MetricId::kPciBusId && dcmi.pcie) {
        struct dcmi_pcie_info_all info{};
        called = true;
        status = dcmi.pcie(card, chip, &info);
        if (!status && info.domain >= 0 && info.domain <= 0xffff &&
            info.bdf_busid <= 0xff && info.bdf_deviceid <= 0x1f &&
            info.bdf_funcid <= 7) {
          result.status = MetricStatus::kSuccess;
          result.type = ValueType::kString;
          std::snprintf(result.string_value, sizeof(result.string_value),
                        "%04x:%02x:%02x.%x", static_cast<unsigned>(info.domain),
                        info.bdf_busid, info.bdf_deviceid, info.bdf_funcid);
        }
      }
#endif
      if (called) {
        if (!result.observation_time_ns) result.observation_time_ns = Now();
        result.backend_error = status;
        if (result.status != MetricStatus::kSuccess) {
          result.status = MetricStatus::kQueryFailed;
#ifdef DCMI_ERR_CODE_NOT_SUPPORT
          if (status == DCMI_ERR_CODE_NOT_SUPPORT)
            result.status = MetricStatus::kNotSupported;
#endif
#ifdef DCMI_ERR_CODE_OPER_NOT_PERMITTED
          if (status == DCMI_ERR_CODE_OPER_NOT_PERMITTED)
            result.status = MetricStatus::kPermissionDenied;
#endif
        }
      }
    }
    results[i] = result;
  }
  return QueryStatus::kSuccess;
}
}  // namespace infini::rt::telemetry::detail
