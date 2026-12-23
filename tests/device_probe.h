#pragma once

#include <infini/rt.h>

#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
#include <cuda_runtime_api.h>
#endif

#include <cstdio>
#include <cstring>

namespace infini::rt::test {
inline bool RunHostTests(int argc, char** argv) {
  return runtime::generated_detail::kDefaultDeviceType == Device::Type::kCpu ||
         (DeviceEnabled<Device::Type::kCpu>::value && argc == 2 &&
          std::strcmp(argv[1], "--host") == 0);
}

// CUDA can leave count untouched when the visibility mask is empty.
// Distinguish that documented outcome from an SDK or configuration error.
template <class Error>
constexpr int DeviceProbeResult([[maybe_unused]] Device::Type type,
                                Error status, Error success, int count) {
#if defined(WITH_NVIDIA) || defined(WITH_HYGON)
  if (type == runtime::generated_detail::kDefaultDeviceType &&
      static_cast<long long>(status) == cudaErrorNoDevice)
    return 77;
#endif
  if (status != success || count < 0) return 1;
  return count == 0 ? 77 : 0;
}

inline int ProbeDevices(Device::Type type, int& count) {
  count = -1;
  const auto status = runtime::GetDeviceCount(type, &count);
  int result = DeviceProbeResult(type, status, runtime::kSuccess, count);
  if (result == 1)
    std::fprintf(stderr, "Device enumeration failed (status=%lld, count=%d)\n",
                 static_cast<long long>(status), count);
  return result;
}

inline int ProbeDevices(Device::Type type) {
  int count;
  return ProbeDevices(type, count);
}
}  // namespace infini::rt::test
