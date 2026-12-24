#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>

#include "extension_capabilities.h"

namespace infini::rt::detail {
// Half-open physical address ranges. Compare lengths with distances instead
// of adding to a device pointer, which can overflow at the top of the VA.
class ActiveRanges {
  std::map<std::uintptr_t, std::size_t> live_;

 public:
  using Range = std::pair<std::uintptr_t, std::size_t>;
  Range insert(std::uintptr_t base, std::size_t size) {
    if (!size) return {};
    auto next = live_.lower_bound(base);
    if (next != live_.end() && next->first - base < size) return *next;
    if (next != live_.begin()) {
      auto prev = std::prev(next);
      if (base - prev->first < prev->second) return *prev;
    }
    live_.emplace_hint(next, base, size);
    return {};
  }
  std::size_t erase(std::uintptr_t base) {
    auto node = live_.extract(base);
    return node.empty() ? 0 : node.mapped();
  }
};

#ifdef INFINI_RT_CHECK_ALLOCATIONS
// Only physical allocations enter this index. An Arena and its own
// slices must never be compared as if they were independent segments.
inline std::size_t AuditRange(void* ptr, std::size_t size) noexcept {
  if (!ptr || runtime_device_type() == Device::Type::kCpu) return 0;
  int index = -1;
  if (runtime::GetDevice(&index) != runtime::kSuccess) {
    std::fputs("InfiniRT allocation audit: device unavailable\n", stderr);
    std::abort();
  }
  const auto type = runtime_device_type();
  const auto context = runtime::AllocationContext(Device(type, index));
  if (context.native_status) {
    std::fputs("InfiniRT allocation audit: context unavailable\n", stderr);
    std::abort();
  }
  struct Registry {
    std::mutex mutex;
    std::map<std::tuple<Device::Type, int, void*>, ActiveRanges> domains;
  };
  // Global allocator destructors may still issue native frees at exit.
  static auto* registry = new Registry;
  std::lock_guard<std::mutex> lock(registry->mutex);
  auto& ranges = registry->domains[{type, index, context.context}];
  const auto base = reinterpret_cast<std::uintptr_t>(ptr);
  if (!size) return ranges.erase(base);
  auto other = ranges.insert(base, size);
  if (other.second) {
    std::fprintf(stderr,
                 "InfiniRT live device allocation overlap: device=%d:%d "
                 "context=%p new=%p bytes=%zu existing=%p bytes=%zu\n",
                 int(type), index, context.context, ptr, size,
                 reinterpret_cast<void*>(other.first), other.second);
    // Neither releasing the new address nor continuing is safe.
    std::abort();
  }
  return 0;
}

template <class F>
runtime::Error AuditAllocation(void** ptr, std::size_t size, F call) {
  auto status = call();
  if (status == runtime::kSuccess && ptr && size) AuditRange(*ptr, size);
  return status;
}

template <class F>
runtime::Error AuditAllocation(void* ptr, F call) {
  // Permit immediate reuse by a concurrent SDK allocation. No lock spans
  // the device call. Treat a failed free as still owned for diagnostics.
  auto bytes = AuditRange(ptr, 0);
  auto status = call();
  if (status != runtime::kSuccess && bytes) AuditRange(ptr, bytes);
  return status;
}
#endif
}  // namespace infini::rt::detail
