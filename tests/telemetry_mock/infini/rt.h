#pragma once

#include <infini/rt/detail/device.h>

namespace infini::rt {

// Kunlun exercises dispatch to an enabled backend without an adapter.
template <>
struct DeviceEnabled<Device::Type::kKunlun> : std::true_type {};

template <>
struct DeviceEnabled<Device::Type::kNvidia> : std::true_type {};

#ifdef INFINI_RT_MOCK_VENDOR_ADAPTERS
template <>
struct DeviceEnabled<Device::Type::kAscend> : std::true_type {};

template <>
struct DeviceEnabled<Device::Type::kHygon> : std::true_type {};

template <>
struct DeviceEnabled<Device::Type::kIluvatar> : std::true_type {};

template <>
struct DeviceEnabled<Device::Type::kMoore> : std::true_type {};

template <>
struct DeviceEnabled<Device::Type::kMetax> : std::true_type {};

template <>
struct DeviceEnabled<Device::Type::kCambricon> : std::true_type {};
#endif

namespace runtime {

inline constexpr int kSuccess = 0;

inline int GetDeviceCount(Device::Type type, int* count) {
#ifdef INFINI_RT_MOCK_VENDOR_ADAPTERS
  (void)type;
#else
  if (type != Device::Type::kNvidia) return 1;
#endif
  *count = 2;
  return kSuccess;
}

}  // namespace runtime

}  // namespace infini::rt
