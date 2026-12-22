#pragma once
#include <infini/rt/extensions.h>

namespace infini::rt::runtime {
// Preserve the first device probe error for capabilities(Device).
ExtensionCapabilities QueryExtensionCapabilities(Error* status);
}  // namespace infini::rt::runtime
