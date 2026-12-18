#include <infini/rt/device_guard.h>
#include <infini/rt/peer_access.h>

#include <set>

namespace infini::rt {
bool EnableAtomicPeerAccess(Device::Type type,
                            const std::vector<int>& devices) {
#if defined(WITH_MOORE)
  if (type != Device::Type::kMoore || devices.size() < 2 ||
      std::set<int>(devices.begin(), devices.end()).size() != devices.size())
    return false;
  for (int src : devices) {
    DeviceGuard guard(type, src);
    if (!guard.active()) return false;
    for (int dst : devices) {
      if (src == dst) continue;
      int access = 0, atomics = 0;
      if (musaDeviceCanAccessPeer(&access, src, dst) != musaSuccess ||
          !access ||
          musaDeviceGetP2PAttribute(&atomics,
                                    musaDevP2PAttrNativeAtomicSupported, src,
                                    dst) != musaSuccess ||
          !atomics)
        return false;
      const auto status = musaDeviceEnablePeerAccess(dst, 0);
      if (status == musaErrorPeerAccessAlreadyEnabled)
        musaGetLastError();
      else if (status != musaSuccess)
        return false;
    }
  }
  return true;
#else
  return false;
#endif
}
}  // namespace infini::rt
