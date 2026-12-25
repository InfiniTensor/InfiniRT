#pragma once
#include <infini/rt/extensions.h>

namespace infini::rt::runtime {
// Stable backend contracts, independent of optional device attributes.
// A device-scoped backend requires one compatible context per device.
struct MemoryCapabilities {
  bool device_identity = false;
  bool current_context = false;
  bool memory_info = false;
  bool device_synchronize = false;
  Error unsupported = static_cast<Error>(1);
  bool has_identity() const { return current_context || device_identity; }
};
const MemoryCapabilities& MemorySupport(Device::Type type) noexcept;

// Preserve the first device probe error for capabilities(Device).
ExtensionCapabilities QueryExtensionCapabilities(Error* status);
// Optional placement hint for large adjacent slices, in bytes.
std::size_t PreferredAllocationGranularity(Device device) noexcept;
// A fresh worker can have a device ordinal but no current context. Bind
// that device only when the driver confirms there is no context to replace.
GraphContext PoolContext(Stream stream);
// A storage owner can be retired by a queue on another device.
GraphContext AllocationContext(Device device) noexcept;
#ifdef WITH_HYGON
// DTK's ordinary query can record a graph tail. A release cannot submit
// a new marker, so use the backend's non-submitting probe.
Error QueryWithoutGraphMarker(Stream stream);
inline Error QueryForReclamation(Stream s) {
  return QueryWithoutGraphMarker(s);
}
#else
inline Error QueryForReclamation(Stream s) { return StreamQuery(s); }
#endif
}  // namespace infini::rt::runtime
