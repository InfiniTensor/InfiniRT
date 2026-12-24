#include "segment_provider.h"

#include <optional>
#include <type_traits>
#include <utility>

#include "event_ops.h"
#include "native_memory.h"
#include "reclamation.h"

namespace infini::rt::detail {
namespace {
// Optional native policies stay in InfiniRT. Unqualified backends fail closed.
template <class Native, class = void>
struct AllocationPolicy {
  static constexpr bool supported = false;
  runtime::Error pending() const { return runtime::kSuccess; }

  runtime::Error retry(runtime::Error status, std::size_t) const {
    return status;
  }
};

template <class Native>
struct AllocationPolicy<
    Native, std::void_t<decltype(Native::AllocationPendingError()),
                        decltype(Native::AllocationIsOOM(
                            std::declval<typename Native::Error>())),
                        decltype(Native::PrepareAllocationRetry(
                            std::declval<typename Native::Error>()))>> {
  static constexpr bool supported = true;
  runtime::Error pending() const {
    return static_cast<runtime::Error>(Native::AllocationPendingError());
  }

  template <class T>
  static auto retry_native(typename T::Error status, std::size_t requested, int)
      -> decltype(T::PrepareAllocationRetry(status, requested),
                  runtime::Error{}) {
    return static_cast<runtime::Error>(
        T::PrepareAllocationRetry(status, requested));
  }

  template <class T>
  static runtime::Error retry_native(typename T::Error status, std::size_t,
                                     long) {
    return T::AllocationIsOOM(status)
               ? static_cast<runtime::Error>(T::PrepareAllocationRetry(status))
               : static_cast<runtime::Error>(status);
  }

  runtime::Error retry(runtime::Error status, std::size_t requested) const {
    return retry_native<Native>(static_cast<typename Native::Error>(status),
                                requested, 0);
  }
};

template <class Fn, class T>
T allocation_policy(Device::Type device, Fn&& fn, T fallback) {
#ifdef WITH_CPU
  if (device == Device::Type::kCpu)
    return fn(AllocationPolicy<runtime::Runtime<Device::Type::kCpu>>{});
#endif
  if (device == runtime::generated_detail::kDefaultDeviceType)
    return fn(
        AllocationPolicy<runtime::generated_detail::DefaultErrorRuntime>{});
  return fallback;
}
}  // namespace

bool CanRecoverAllocation(Device::Type type) {
  return allocation_policy(
      type, [](auto policy) { return policy.supported; }, false);
}

std::byte* SegmentProvider::allocate(NativeSegment& segment, std::size_t size,
                                     const PoolLayout& layout,
                                     bool allow_retry) {
  auto request = [&](std::size_t bytes) {
    // Only classify an OOM attributable to this attempt. Preserve unrelated
    // driver errors, and keep a non-null result owned through rollback.
    const auto pending = allocation_policy(
        device_.type(), [](auto p) { return p.pending(); }, runtime::kSuccess);
    segment.bytes = bytes;
    auto e = stream_
                 ? runtime::NativeMallocAsync(&segment.address, bytes, stream_)
                 : runtime::NativeMalloc(&segment.address, bytes);
    if (e != runtime::kSuccess && !segment.address &&
        pending == runtime::kSuccess) {
      const auto retry = allocation_policy(
          device_.type(), [&](auto p) { return p.retry(e, bytes); }, e);
      if (retry == runtime::kSuccess) {
        if (allow_retry) throw Exhausted(e);
      } else {
        e = retry;
      }
    }
    Check(e, "allocate pool segment");
  };

  // Avoid crossing an SDK page boundary for already aligned allocations.
  // Check every new base. After a mismatch, request padding on future growth.
  if (needs_padding_.load(std::memory_order_relaxed)) {
    request(layout.physical(size));
  } else {
    request(size);
    if (layout.padding && layout.offset(segment.address)) {
      needs_padding_.store(true, std::memory_order_relaxed);
      Check(release(segment), "release unaligned pool segment");
      request(layout.physical(size));
    }
  }
  return layout.start(segment.address);
}

void SegmentProvider::check_before_release() const {
  if (check_errors_)
    Check(runtime::PeekAtLastError(), "pending error before pool free");
}

runtime::Error SegmentProvider::release(NativeSegment& segment) {
  std::optional<PhysicalPhase> phase;
  if (!stream_ && device_.type() != Device::Type::kCpu) phase.emplace();
  // A failed free may have consumed the address. Never submit it twice.
  const auto owned = std::exchange(segment, {});
  const auto status = stream_ ? runtime::NativeFreeAsync(owned.address, stream_)
                              : runtime::NativeFree(owned.address);
  if (status != runtime::kSuccess) {
    PhysicalPhase::report(status, owned.bytes);
    std::lock_guard<std::mutex> lock(mutex_);
    ++diagnostics_.ambiguous_blocks;
    diagnostics_.ambiguous_bytes += owned.bytes;
    diagnostics_.last_error = status;
  }
  return status;
}

PoolFreeDiagnostics SegmentProvider::diagnostics() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return diagnostics_;
}

void SegmentProvider::check_diagnostics() const {
  const auto diag = diagnostics();
  if (diag.ambiguous_blocks)
    Check(diag.last_error, "uncertain pool free outcome");
}

}  // namespace infini::rt::detail
