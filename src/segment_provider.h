#pragma once

#include <infini/rt/memory_pool_types.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace infini::rt::detail {
// One layout for the SDK segment and every slice carved out of it.
// Account for worst-case base padding in fixed reservations unless the
// driver guarantees the requested alignment. Slices need no extra space.
struct PoolLayout {
  static constexpr std::size_t default_alignment = 256;
  std::size_t alignment;
  std::size_t padding;

  PoolLayout(Device d, std::size_t bytes) : alignment(bytes) {
    if (!bytes || (bytes & (bytes - 1)))
      throw std::invalid_argument("alignment must be a nonzero power of two");
    using Native = runtime::generated_detail::DefaultErrorRuntime;
    constexpr auto guaranteed = Native::kAllocationAlignment;
    static_assert(guaranteed && !(guaranteed & (guaranteed - 1)));
    const bool aligned = d.type() == Native::kDeviceType && bytes <= guaranteed;
    padding = aligned ? 0 : bytes - 1;
  }

  std::size_t down(std::size_t bytes) const noexcept {
    return bytes & ~(alignment - 1);
  }
  static std::size_t add(std::size_t bytes, std::size_t extra) {
    if (bytes > SIZE_MAX - extra)
      throw std::length_error("allocator request exceeds addressable size");
    return bytes + extra;
  }
  std::size_t rounded(std::size_t bytes) const {
    return down(add(bytes, alignment - 1));
  }
  std::size_t physical(std::size_t bytes) const { return add(bytes, padding); }
  std::size_t usable(std::size_t limit) const noexcept {
    return limit > padding ? down(limit - padding) : 0;
  }
  std::size_t offset(void* raw) const noexcept {
    return (-reinterpret_cast<std::uintptr_t>(raw)) & (alignment - 1);
  }
  std::byte* start(void* raw) const {
    auto skip = offset(raw);
    if (!raw || skip > padding)
      throw std::runtime_error("invalid native allocation alignment");
    return static_cast<std::byte*>(raw) + skip;
  }
};

// Only protect the last idle block if failed growth can be distinguished
// from an unrelated SDK fault. Unknown backends must use idle memory first.
bool CanRecoverAllocation(Device::Type type);

// Geometric growth is separate from error classification. For drivers
// without attributable OOM errors, only speculate within observed free
// memory. Never consume a driver error to retry an ambiguous allocation.
struct SegmentGrowth {
  std::size_t bytes;
  bool reclaim_idle = false;
};

inline SegmentGrowth PlanGrowth(Device device, std::size_t requested,
                                std::size_t previous,
                                const PoolLayout& layout) {
  if (!previous || requested <= previous) return {requested};
  const auto target = previous <= (SIZE_MAX - layout.padding) / 2
                          ? std::max(requested, previous * 2)
                          : requested;
  if (!CanRecoverAllocation(device.type())) {
    std::size_t free = 0, total = 0;
    if (runtime::MemGetInfo(&free, &total) != runtime::kSuccess ||
        std::min(free, total) < layout.physical(target))
      return {requested, true};
  }
  return {target};
}

// Only the leftmost fragment owns a segment. Interior addresses are never
// passed to the SDK. The caller detaches a whole segment before releasing it.
struct NativeSegment {
  void* address = nullptr;
  std::size_t bytes = 0;
};

struct Exhausted : std::runtime_error {
  Exhausted() : std::runtime_error("arena capacity exhausted") {}
  explicit Exhausted(runtime::Error status)
      : std::runtime_error("pool out of memory, status=" +
                           std::to_string(static_cast<long long>(status))) {}
};

// Native storage only. Both clients own their indexes, stream ordering,
// and eviction decisions. No callbacks into either allocator.
class SegmentProvider {
 public:
  SegmentProvider(Device device, runtime::Stream stream, bool asynchronous,
                  bool check_errors)
      : device_(device),
        stream_(asynchronous ? stream : nullptr),
        check_errors_(check_errors) {}

  bool asynchronous() const noexcept { return stream_ != nullptr; }
  std::byte* allocate(NativeSegment&, std::size_t, const PoolLayout&,
                      bool allow_retry);
  void check_before_release() const;
  runtime::Error release(NativeSegment&);
  PoolFreeDiagnostics diagnostics() const;
  void check_diagnostics() const;

 private:
  const Device device_;
  const runtime::Stream stream_;
  const bool check_errors_;
  std::atomic<bool> needs_padding_{false};
  mutable std::mutex mutex_;
  PoolFreeDiagnostics diagnostics_;
};
}  // namespace infini::rt::detail
