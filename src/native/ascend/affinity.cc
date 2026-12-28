#include <infini/rt.h>

#include <cstdio>

#if __has_include(<driver/ascend_hal.h>)
#include <driver/ascend_hal.h>
#endif

namespace infini::rt::runtime {

bool Runtime<Device::Type::kAscend>::PciBusId(int device, char* id,
                                              int capacity) {
#if __has_include(<driver/ascend_hal.h>)
  // The HAL takes a logical ID, not the visible ordinal passed to ACL.
  const auto resolve = Extensions().LogicDeviceId;
  std::int32_t logical = -1;
  std::int64_t bdf = -1;
  if (!resolve || resolve(device, &logical) != kSuccess || logical < 0 ||
      halGetDeviceInfo(logical, MODULE_TYPE_PCIE, INFO_TYPE_ID, &bdf) != 0 ||
      bdf < 0 || bdf > 0xffffffffLL)
    return false;
  const auto address = static_cast<unsigned>(bdf);
  const int size =
      std::snprintf(id, capacity, "%04x:%02x:%02x.%x", address >> 16,
                    (address >> 8) & 255, (address >> 3) & 31, address & 7);
  return size > 0 && size < capacity;
#else
  return false;
#endif
}

}  // namespace infini::rt::runtime
