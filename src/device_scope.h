#pragma once

#include <infini/rt/device_guard.h>

namespace infini::rt::detail {
#ifdef WITH_NVIDIA
// cudaSetDevice selects the primary context even on the current device.
// Keep the extra native state private to the library so a guard built with
// older installed headers retains its original layout.
class DeviceScope {
 public:
  DeviceScope(Device::Type type, int index, bool required = false)
      : context_(type), guard_(type, index, required) {}
  ~DeviceScope() noexcept {
    if (context_.saved) guard_.restore_index_ = false;
  }
  bool active() const noexcept { return guard_.active(); }

 private:
  // Outlive the guard, including when its required selection throws.
  struct Context {
    explicit Context(Device::Type target) noexcept;
    ~Context() noexcept;
    Device::Type previous = runtime_device_type();
    CUcontext saved = nullptr;
  } context_;
  DeviceGuard guard_;
};
#else
using DeviceScope = DeviceGuard;
#endif
}  // namespace infini::rt::detail
