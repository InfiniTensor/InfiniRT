#pragma once
#include <infini/rt/extensions.h>

namespace infini::rt::runtime {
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
Error QueryWithoutGraphMarker(Stream stream);
#endif
}  // namespace infini::rt::runtime
