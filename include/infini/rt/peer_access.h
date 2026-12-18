#pragma once
#include <infini/rt.h>

#include <vector>

namespace infini::rt {
// Enable direct device-memory access for a set of local devices. A true
// result guarantees native peer atomics in both directions for every pair.
// Enabling is idempotent and leaves the caller's device unchanged.
bool EnableAtomicPeerAccess(Device::Type type, const std::vector<int>& devices);
}  // namespace infini::rt
