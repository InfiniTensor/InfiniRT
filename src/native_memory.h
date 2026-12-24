#pragma once
#include <infini/rt.h>
#ifdef INFINI_RT_CHECK_ALLOCATIONS
#include "allocation_audit.h"
#endif

namespace infini::rt::detail {
// Called only when the completion queue has already confirmed device work.
bool ReleaseCompletedStorage(const runtime::GraphContext&, void*) noexcept;
}  // namespace infini::rt::detail

// Internal dispatch endpoints. Never route backing storage through the pool.
namespace infini::rt::runtime {
Error NativeMalloc(void**, std::size_t);
Error NativeMallocAsync(void**, std::size_t, Stream);
Error NativeFree(void*);
Error NativeFreeAsync(void*, Stream);
// Return the context verified when the pooled client was established.
Error AllocatePooledStorage(void**, std::size_t, GraphContext& owner);

// Keep SDK dispatch separate from physical accounting. A pointer to a
// null stream denotes an explicit request on the SDK default stream.
inline Error AllocatePhysical(void** ptr, std::size_t bytes,
                              const Stream* stream = nullptr,
                              bool linear = false) {
  auto call = [&] {
    if (stream) return NativeMallocAsync(ptr, bytes, *stream);
    using Native = generated_detail::DefaultErrorRuntime;
    return linear ? Native::MallocLinear(ptr, bytes, NativeMalloc)
                  : NativeMalloc(ptr, bytes);
  };
#ifdef INFINI_RT_CHECK_ALLOCATIONS
  return detail::AuditAllocation(ptr, bytes, call);
#else
  return call();
#endif
}

inline Error FreePhysical(void* ptr, const Stream* stream = nullptr) {
  auto call = [&] {
    return stream ? NativeFreeAsync(ptr, *stream) : NativeFree(ptr);
  };
#ifdef INFINI_RT_CHECK_ALLOCATIONS
  return detail::AuditAllocation(ptr, call);
#else
  return call();
#endif
}

// An attempted native free can consume the address even on error.
Error ReleaseStorage(void*, bool& native_attempted) noexcept;
}  // namespace infini::rt::runtime
