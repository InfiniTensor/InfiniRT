#ifndef INFINI_RT_DEVICE_GUARD_H_
#define INFINI_RT_DEVICE_GUARD_H_

#include <infini/rt.h>

#include <cstdio>
#include <stdexcept>

namespace infini::rt {
#if defined(WITH_NVIDIA) || defined(WITH_ASCEND)
namespace detail {
class DeviceScope;
}
#endif

// Select the owning resource's device and restore this thread's prior
// selection.
class DeviceGuard {
 public:
  DeviceGuard(Device::Type target_type, int target_index) noexcept
      : previous_type_(runtime_device_type()) {
    if (!enabled(target_type, AllDeviceTypes{})) {
      std::fputs("InfiniRT device scope unsupported target device type\n",
                 stderr);
      restored_ = true;
      return;
    }
    const auto previous_status = runtime::GetDevice(&previous_index_);
    restore_index_ = previous_status == runtime::kSuccess;
#ifdef WITH_ASCEND
    if (!unbound(previous_type_, previous_status))
      warn(previous_status, "read previous device");
#else
    warn(previous_status, "read previous device");
#endif
    if (restore_index_ && previous_type_ == target_type &&
        previous_index_ == target_index) {
      active_ = true;
      return;
    }
    set_runtime_device_type(target_type);
    const auto status = runtime::SetDevice(target_index);
    active_ = status == runtime::kSuccess;
    warn(status, "select target device");
    if (!active_) restore();
  }

  DeviceGuard(Device::Type target_type, int target_index, bool required)
      : DeviceGuard(target_type, target_index) {
    if (required && !active_)
      throw std::runtime_error("cannot select runtime device");
  }

  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;
  DeviceGuard(DeviceGuard&&) = delete;
  DeviceGuard& operator=(DeviceGuard&&) = delete;
  ~DeviceGuard() noexcept { restore(); }

  bool active() const noexcept { return active_; }

 private:
#if defined(WITH_NVIDIA) || defined(WITH_ASCEND)
  friend class detail::DeviceScope;
#endif
  template <Device::Type... types>
  static bool enabled(Device::Type type, List<types...>) noexcept {
    return ((type == types && DeviceEnabled<types>::value) || ...);
  }

#ifdef WITH_ASCEND
  // An ACL worker can enter its first guard before a current context exists.
  // There is no prior ordinal to restore. Still select the requested device
  // and report every selection or restoration failure, including this code.
  static bool unbound(Device::Type type,
                      runtime::Error status) noexcept {
#ifdef ACL_ERROR_RT_CONTEXT_NULL
    constexpr auto no_context = ACL_ERROR_RT_CONTEXT_NULL;
#else
    constexpr auto no_context = 107002;  // Older ACL headers omit the macro.
#endif
    return type == Device::Type::kAscend && status == no_context;
  }
#endif

  static void warn(runtime::Error status, const char* operation) noexcept {
    if (status != runtime::kSuccess)
      std::fprintf(stderr, "InfiniRT device scope %s error=%lld\n", operation,
                   static_cast<long long>(status));
  }
  void restore() noexcept {
    if (restored_) return;
    restored_ = true;
    set_runtime_device_type(previous_type_);
    if (restore_index_)
      warn(runtime::SetDevice(previous_index_), "restore previous device");
  }

  Device::Type previous_type_;
  int previous_index_ = 0;
  bool restore_index_ = false;
  bool active_ = false;
  bool restored_ = false;
};

}  // namespace infini::rt

#endif
