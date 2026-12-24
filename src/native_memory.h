#pragma once
#include <infini/rt.h>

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
// An attempted native free can consume the address even on error.
Error ReleaseStorage(void*, bool& native_attempted) noexcept;
}  // namespace infini::rt::runtime
