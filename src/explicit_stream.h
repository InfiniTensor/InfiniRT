#pragma once

#include <infini/rt.h>

#include <stdexcept>

namespace infini::rt::detail {
inline void RequireExplicitStream(Device device, runtime::Stream stream) {
  if (device.type() == Device::Type::kCpu) return;
  if (!stream) throw std::invalid_argument("explicit stream required");
  // Deferred event recording may happen on another host thread. Some
  // CUDA-compatible SDKs expose only a subset of the default stream macros.
#ifdef cudaStreamPerThread
  if (stream == cudaStreamPerThread)
    throw std::invalid_argument("per-thread default stream");
#endif
#ifdef cudaStreamLegacy
  if (stream == cudaStreamLegacy)
    throw std::invalid_argument("legacy default stream");
#endif
}
}  // namespace infini::rt::detail
