#pragma once
#include <infini/rt/extensions.h>

namespace infini::rt::runtime {
// Preserve the first device probe error for capabilities(Device).
ExtensionCapabilities QueryExtensionCapabilities(Error* status);
// A fresh worker can have a device ordinal but no current context. Bind
// that device only when the driver confirms there is no context to replace.
GraphContext PoolContext(Stream stream);
}  // namespace infini::rt::runtime
