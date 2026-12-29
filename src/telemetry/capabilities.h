#ifndef INFINI_RT_TELEMETRY_CAPABILITIES_H_
#define INFINI_RT_TELEMETRY_CAPABILITIES_H_
#include <infini/rt/telemetry.h>
namespace infini::rt::telemetry::detail {
inline bool Known(MetricId id) {
  switch (id) {
    case MetricId::kDeviceName:
    case MetricId::kDeviceUuid:
    case MetricId::kPciBusId:
    case MetricId::kMemoryTotal:
    case MetricId::kMemoryFree:
    case MetricId::kMemoryUsedRatio:
    case MetricId::kCoreClock:
    case MetricId::kMemoryClock:
    case MetricId::kPcieTxThroughput:
    case MetricId::kPcieRxThroughput:
    case MetricId::kPowerUsage:
    case MetricId::kChipTemperature:
    case MetricId::kPowerLimit:
    case MetricId::kPcieLinkGeneration:
    case MetricId::kPcieLinkWidth:
    case MetricId::kPcieLinkPayloadCapacity:
    case MetricId::kPcieTxBandwidthRatio:
    case MetricId::kPcieRxBandwidthRatio:
    case MetricId::kComputeUtilizationRatio:
    case MetricId::kMemoryUtilizationRatio:
      return true;
  }
  return false;
}
inline bool VendorCandidate(Device::Type type, MetricId id) {
  if (type == Device::Type::kCambricon) {
    switch (id) {
      case MetricId::kDeviceName:
      case MetricId::kDeviceUuid:
      case MetricId::kPciBusId:
      case MetricId::kMemoryTotal:
      case MetricId::kMemoryFree:
      case MetricId::kMemoryUsedRatio:
      case MetricId::kComputeUtilizationRatio:
      case MetricId::kCoreClock:
      case MetricId::kPowerUsage:
      case MetricId::kPowerLimit:
      case MetricId::kChipTemperature:
      case MetricId::kPcieLinkGeneration:
      case MetricId::kPcieLinkWidth:
      case MetricId::kPcieLinkPayloadCapacity:
        return true;
      default:
        return false;
    }
  }
  if (type == Device::Type::kThead) {
    switch (id) {
      case MetricId::kDeviceName:
      case MetricId::kPciBusId:
      case MetricId::kMemoryTotal:
      case MetricId::kMemoryFree:
      case MetricId::kMemoryUsedRatio:
      case MetricId::kComputeUtilizationRatio:
      case MetricId::kMemoryUtilizationRatio:
      case MetricId::kCoreClock:
      case MetricId::kMemoryClock:
      case MetricId::kPowerUsage:
      case MetricId::kChipTemperature:
        return true;
      default:
        return false;
    }
  }
  if (type == Device::Type::kHygon) {
    switch (id) {
      case MetricId::kDeviceName:
      case MetricId::kPciBusId:
      case MetricId::kMemoryTotal:
      case MetricId::kMemoryFree:
      case MetricId::kMemoryUsedRatio:
      case MetricId::kComputeUtilizationRatio:
      case MetricId::kMemoryUtilizationRatio:
      case MetricId::kCoreClock:
      case MetricId::kMemoryClock:
      case MetricId::kPowerUsage:
      case MetricId::kPowerLimit:
      case MetricId::kChipTemperature:
      case MetricId::kPcieLinkGeneration:
      case MetricId::kPcieLinkWidth:
      case MetricId::kPcieLinkPayloadCapacity:
        return true;
      default:
        return false;
    }
  }
  if (type == Device::Type::kAscend) {
    switch (id) {
      case MetricId::kPowerUsage:
      case MetricId::kChipTemperature:
      case MetricId::kComputeUtilizationRatio:
      case MetricId::kMemoryUsedRatio:
      case MetricId::kMemoryTotal:
      case MetricId::kMemoryFree:
      case MetricId::kMemoryUtilizationRatio:
      case MetricId::kMemoryClock:
      case MetricId::kCoreClock:
      case MetricId::kDeviceName:
      case MetricId::kPciBusId:
        return true;
      default:
        return false;
    }
  }
  switch (id) {
    case MetricId::kDeviceName:
    case MetricId::kDeviceUuid:
    case MetricId::kPciBusId:
    case MetricId::kMemoryTotal:
    case MetricId::kMemoryFree:
    case MetricId::kMemoryUsedRatio:
    case MetricId::kCoreClock:
    case MetricId::kMemoryClock:
    case MetricId::kPowerUsage:
    case MetricId::kChipTemperature:
    case MetricId::kPcieLinkGeneration:
    case MetricId::kPcieLinkWidth:
    case MetricId::kPcieLinkPayloadCapacity:
    case MetricId::kComputeUtilizationRatio:
      return type == Device::Type::kMoore || type == Device::Type::kMetax ||
             type == Device::Type::kIluvatar;
    case MetricId::kMemoryUtilizationRatio:
      return type == Device::Type::kIluvatar;
    case MetricId::kPcieTxThroughput:
    case MetricId::kPcieRxThroughput:
    case MetricId::kPcieTxBandwidthRatio:
    case MetricId::kPcieRxBandwidthRatio:
      return type == Device::Type::kIluvatar || type == Device::Type::kMetax;
    default:
      return false;
  }
}
}  // namespace infini::rt::telemetry::detail
#endif
