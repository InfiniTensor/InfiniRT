#pragma once

namespace infini::rt::detail {

using PciBusQuery = bool (*)(int, char*, int);

// Only a successful, explicit accelerator selection can own a CPU mask.
void OnDeviceSelected(int device, PciBusQuery query,
                      const char* inventory = "/sys/bus/pci/devices") noexcept;

}  // namespace infini::rt::detail
