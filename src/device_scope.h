#pragma once

#include <infini/rt/device_guard.h>

namespace infini::rt::detail {
#if defined(WITH_NVIDIA) || defined(WITH_ASCEND)
// Selecting the same device can still replace a user context.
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
#ifdef WITH_ASCEND
    aclrtContext saved = nullptr;
#else
    CUcontext saved = nullptr;
#endif
  } context_;
  DeviceGuard guard_;
};
#else
using DeviceScope = DeviceGuard;
#endif

// The last shared allocation can outlive the pool and be dropped on a
// different thread. A device ordinal alone cannot select a user context.
class PoolCleanupScope {
 public:
  PoolCleanupScope(Device device,
                   [[maybe_unused]] const runtime::GraphContext& owner)
      :
#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
        binding_(owner),
#endif
        device_(device.type(), device.index(), true) {
#ifdef WITH_ASCEND
    // DeviceScope already saved the caller's context, including across
    // devices. ACL has no context stack, so bind after device selection.
    if (device.type() == Device::Type::kAscend && owner.valid()) {
      aclrtContext current = nullptr;
      if (owner.device != device || !owner.context ||
          aclrtGetCurrentContext(&current) != ACL_SUCCESS ||
          (current != owner.context &&
           aclrtSetCurrentContext(owner.context) != ACL_SUCCESS))
        throw std::runtime_error("cannot enter Ascend cleanup context");
    }
#endif
  }

 private:
#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
  struct Binding {
    explicit Binding(const runtime::GraphContext& owner);
    ~Binding() noexcept;
    bool pushed = false;
#ifdef WITH_HYGON
    int previous_device = 0;
#endif
  } binding_;
#endif
  DeviceScope device_;
};
}  // namespace infini::rt::detail
