#include <infini/rt/tensor.h>

#include <algorithm>
#include <atomic>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#include "capture_scope.h"
#include "device_scope.h"
#include "extension_capabilities.h"
#include "memory_policy.h"
#include "native_memory.h"
#include "reclamation.h"

namespace infini::rt {
namespace {
using Size = std::size_t;
using Stride = std::ptrdiff_t;
constexpr Size limit = std::numeric_limits<Stride>::max();

Size mul(Size x, Size y) {
  if (x && y > limit / x) throw std::length_error("layout product overflow");
  return x * y;
}
Size add(Size x, Size y) {
  if (y > limit || x > limit - y)
    throw std::length_error("layout span overflow");
  return x + y;
}
Size magnitude(Stride x) { return x < 0 ? Size(-(x + 1)) + 1 : Size(x); }
Size width(DataType dtype) {
  if (static_cast<unsigned>(dtype) > static_cast<unsigned>(DataType::kBool))
    throw std::invalid_argument("invalid data type");
  return kDataTypeToSize.at(dtype);
}
uintptr_t address(const void* p) { return reinterpret_cast<uintptr_t>(p); }
void validate_range(Size cap, Size offset, Size bytes) {
  if (offset > cap || bytes > cap - offset)
    throw std::out_of_range("storage bounds");
}

void normalize(Layout& l) {
  if (l.format)
    throw std::invalid_argument("opaque format cannot be viewed as strided");
  if (l.strides.empty()) {
    l.strides.resize(l.shape.size());
    Size stride = 1;
    for (Size i = l.shape.size(); i-- > 0;) {
      l.strides[i] = static_cast<Stride>(stride);
      stride = mul(stride, l.shape[i]);
    }
  }
  if (l.shape.size() != l.strides.size())
    throw std::invalid_argument("stride rank mismatch");
}

LayoutInfo inspect(const Layout& l) {
  auto bytes = width(l.dtype);
  if (std::find(l.shape.begin(), l.shape.end(), 0) != l.shape.end())
    return {0, 0, 0, true, Overlap::No};
  Size before = 0, after = 0, count = 1;
  bool contiguous = true;
  std::vector<std::pair<Size, Size>> axes;
  for (Size i = l.shape.size(); i-- > 0;) {
    const Size n = l.shape[i];
    if (n == 1) continue;
    Stride s = l.strides[i];
    if (s < 0 || Size(s) != count) contiguous = false;
    count = mul(count, n);
    auto& side = s < 0 ? before : after;
    side = add(side, mul(n - 1, magnitude(s)));
    axes.emplace_back(magnitude(s), n);
  }
  (void)mul(count, bytes);
  std::sort(axes.begin(), axes.end());
  Size extent = 1;
  Overlap alias = Overlap::No;
  for (auto [stride, n] : axes) {
    if (!stride) {
      alias = Overlap::Yes;
      break;
    }
    if (stride < extent) alias = Overlap::Unknown;
    extent = add(extent, mul(stride, n - 1));
  }
  return {count, mul(before, bytes), mul(add(add(before, after), 1), bytes),
          contiguous, alias};
}
Layout layout(const TensorView& v) {
  return {{v.shape().begin(), v.shape().end()},
          v.dtype(),
          {v.strides().begin(), v.strides().end()}};
}
struct DeviceAllocation : detail::ReadyStorage {
  explicit DeviceAllocation(Device d) {
    context.device = d;
    destroy = reclaim;
  }

  static void release(DeviceAllocation* allocation) noexcept {
    if (!allocation->address) {
      delete allocation;
      return;
    }
    if (detail::CaptureScope::defer(allocation)) return;
    // Confirmed slices must be available to all clients, not stranded
    // in a queue-local exact-size cache until the next drain.
    if (detail::Reclaimer::Scope::completed(allocation->context) &&
        detail::ReleaseCompletedStorage(allocation->context,
                                        allocation->address)) {
      delete allocation;
      return;
    }
    if (!detail::Reclaimer::Scope::cache(allocation)) reclaim(allocation);
  }
  static void reclaim(detail::ReclaimNode* node) noexcept {
    auto* allocation = static_cast<DeviceAllocation*>(node);
    if (detail::CaptureScope::defer(allocation)) return;
    const auto& owner = allocation->context;
    auto d = owner.device;
    std::optional<detail::PhysicalPhase> phase;
    if (d.type() != Device::Type::kCpu) phase.emplace();
    bool attempted = false;
    auto status = static_cast<runtime::Error>(1);
    try {
      detail::PoolCleanupScope guard(d, owner);
      if (owner.valid()) {
        const auto current = runtime::AllocationContext(d);
        if (current.native_status)
          status = static_cast<runtime::Error>(current.native_status);
        else if (owner.matches(current))
          status = runtime::ReleaseStorage(allocation->address, attempted);
      } else if (!runtime::MemorySupport(d.type()).current_context) {
        status = runtime::ReleaseStorage(allocation->address, attempted);
      }
    } catch (...) {
      // Failure to select the allocation context precedes dispatch.
    }
    if (status != runtime::kSuccess) {
      detail::PhysicalPhase::report(status, allocation->capacity);
      if (!attempted) {
        std::fprintf(stderr,
                     "InfiniRT storage cleanup deferred for retry, error=%lld, "
                     "bytes=%zu\n",
                     static_cast<long long>(status), allocation->capacity);
        detail::Reclaimer::postpone(allocation);
        return;
      }
      // The SDK may have consumed the address. Drop the record without
      // ever publishing it for reuse or retry.
      std::fprintf(stderr,
                   "InfiniRT storage free outcome unknown, error=%lld, "
                   "bytes=%zu\n",
                   static_cast<long long>(status), allocation->capacity);
    }
    delete allocation;
  }
};
std::atomic<uint64_t> next_id{1};
}  // namespace

LayoutInfo inspect_layout(const Layout& layout) {
  auto l = layout;
  normalize(l);
  return inspect(l);
}
bool aligned(const void* p, Size n) noexcept {
  return n && address(p) % n == 0;
}

Overlap overlap(const TensorView& a, const TensorView& b) {
  auto x = inspect_layout(layout(a)), y = inspect_layout(layout(b));
  if (!x.elements || !y.elements) return Overlap::No;
  if (a.device() != b.device() || !a.data() || !b.data())
    return Overlap::Unknown;
  if (a.data() == b.data()) return Overlap::Yes;
  if (address(a.data()) < x.bytes_before_origin ||
      address(b.data()) < y.bytes_before_origin)
    return Overlap::Unknown;
  auto p = address(a.data()) - x.bytes_before_origin,
       q = address(b.data()) - y.bytes_before_origin;
  if (x.span_bytes > UINTPTR_MAX - p || y.span_bytes > UINTPTR_MAX - q)
    return Overlap::Unknown;
  if (p + x.span_bytes <= q || q + y.span_bytes <= p) return Overlap::No;
  return x.contiguous && y.contiguous ? Overlap::Yes : Overlap::Unknown;
}

Storage::Storage(Device d, void* p, Size n, std::shared_ptr<void> owner,
                 MemoryKind kind, Access a)
    : device_(d),
      base_(p),
      bytes_(n),
      retained_bytes_(n),
      owner_(std::move(owner)),
      kind_(kind),
      access_(a),
      id_(next_id.fetch_add(1, std::memory_order_relaxed)) {}

Storage Storage::import(Device d, void* p, Size n, std::shared_ptr<void> owner,
                        MemoryKind kind, Access a) {
  if (d.index() < 0 ||
      static_cast<unsigned>(d.type()) >=
          static_cast<unsigned>(Device::Type::kCount) ||
      (d.type() == Device::Type::kCpu && d.index() != 0) ||
      ((kind == MemoryKind::Device) == (d.type() == Device::Type::kCpu)))
    throw std::invalid_argument("invalid memory device");
  if ((n && !p) || owner.use_count() == 0 || n > UINTPTR_MAX - address(p))
    throw std::invalid_argument("invalid external storage");
  return Storage(d, p, n, std::move(owner), kind, a);
}
Storage Storage::allocate(Device d, Size n) {
  if (n && detail::managed_capture_active())
    throw std::logic_error("storage allocation during graph capture");
  detail::DeviceScope guard(d.type(), d.index(), true);
  // Each checkout gets a fresh control block. A weak reference to a retired
  // allocation can never lock a subsequent tenant of the same address.
  DeviceAllocation* recycled = nullptr;
  const bool accelerator = n && d.type() != Device::Type::kCpu;
  const bool direct =
      accelerator && detail::DefaultMemoryOptions(d.type()).policy ==
                         MemoryPoolPolicy::Direct;
  if (direct)
    recycled = static_cast<DeviceAllocation*>(
        detail::Reclaimer::take(runtime::AllocationContext(d), n));
  std::shared_ptr<DeviceAllocation> allocation(
      recycled ? recycled : new DeviceAllocation(d), DeviceAllocation::release);
  if (n && !recycled) {
    void* ptr = nullptr;
    auto e = accelerator && !direct
                 ? runtime::AllocatePooledStorage(&ptr, n, allocation->context)
                 : runtime::Malloc(&ptr, n);
    if (e != runtime::kSuccess)
      throw std::runtime_error("Malloc: " +
                               std::to_string(static_cast<long long>(e)));
    if (direct) {
      allocation->context = runtime::AllocationContext(d);
      if (!allocation->context.valid() &&
          runtime::MemorySupport(d.type()).current_context) {
        // First use can bind a context. Resolve it while we still have the
        // allocating thread and guard. Never publish an unidentified owner.
        allocation->context = runtime::AllocationContext(d);
        if (!allocation->context.valid()) {
          detail::Check(runtime::Free(ptr), "roll back unidentified storage");
          throw std::runtime_error(
              "cannot identify storage context, status=" +
              std::to_string(allocation->context.native_status));
        }
      }
    }
    allocation->capacity = n;
    allocation->address = ptr;
  }
  auto* p = allocation->address;
  std::shared_ptr<void> owner(allocation, p);
  return Storage(
      d, p, n, std::move(owner),
      d.type() == Device::Type::kCpu ? MemoryKind::Host : MemoryKind::Device,
      Access::ReadWrite);
}
Storage Storage::region(Size offset, Size n) const {
  if (!valid()) throw std::invalid_argument("empty storage owner");
  validate_range(bytes_, offset, n);
  Storage result = *this;
  result.base_ = reinterpret_cast<void*>(address(base_) + offset);
  result.bytes_ = n;
  return result;
}

Tensor::Tensor(Storage s, TensorView v)
    : storage_(std::move(s)), view_(std::move(v)) {}
Tensor Tensor::bind(Storage s, Size offset, Layout l, Access access) {
  normalize(l);
  auto info = inspect(l);
  if (!s.valid()) throw std::invalid_argument("empty storage owner");
  if (access == Access::ReadWrite &&
      (s.access() != Access::ReadWrite || info.internal_overlap != Overlap::No))
    throw std::invalid_argument("cannot guarantee exclusive writes");
  if (offset < info.bytes_before_origin)
    throw std::out_of_range("negative stride underflow");
  validate_range(s.capacity(), offset - info.bytes_before_origin,
                 info.span_bytes);
  void* p = reinterpret_cast<void*>(address(s.data()) + offset);
  if (info.elements && !aligned(p, width(l.dtype)))
    throw std::invalid_argument("misaligned data");
  s.access_ = access;
  TensorView v(p, l.shape, l.dtype, s.device(), l.strides);
  return Tensor(std::move(s), std::move(v));
}
Tensor Tensor::empty(Device d, Layout l, Allocator* a) {
  normalize(l);
  auto info = inspect(l);
  if (info.internal_overlap != Overlap::No)
    throw std::invalid_argument("ambiguous output layout");
  auto s = a ? a->allocate(d, info.span_bytes)
             : Storage::allocate(d, info.span_bytes);
  if (s.device() != d) throw std::invalid_argument("wrong allocator device");
  return bind(std::move(s), info.bytes_before_origin, std::move(l));
}
Size Tensor::byte_offset() const noexcept {
  return address(view_.data()) - address(storage_.data());
}
void Tensor::require(Access a) const {
  if (!storage_.valid()) throw std::invalid_argument("moved-from tensor");
  if (a == Access::ReadWrite && storage_.access() != a)
    throw std::invalid_argument("read-only tensor");
}
Tensor Tensor::slice(Size axis, Size first, Size count, Size step) const {
  auto l = layout(view_);
  Size n = l.shape.at(axis);
  if (!step || first > n ||
      (count && (first == n || count - 1 > (n - 1 - first) / step)))
    throw std::out_of_range("invalid slice");
  auto s = l.strides[axis];
  l.shape[axis] = count;
  // A singleton or empty slice never advances along this axis.
  if (count > 1 && step != 1) {
    const auto stride = static_cast<Stride>(mul(magnitude(s), step));
    l.strides[axis] = s < 0 ? -stride : stride;
  }
  auto offset = byte_offset();
  if (count && view_.numel()) {
    auto delta = mul(mul(first, magnitude(s)), width(l.dtype));
    offset = s < 0 ? offset - delta : offset + delta;
  }
  return bind(storage_, offset, std::move(l), storage_.access());
}
Tensor Tensor::permute(const std::vector<Size>& axes) const {
  if (axes.size() != view_.ndim()) throw std::invalid_argument("axis rank");
  auto l = layout(view_);
  std::vector<bool> seen(axes.size());
  for (Size i = 0; i < axes.size(); ++i) {
    auto a = axes[i];
    if (a >= axes.size() || seen[a])
      throw std::invalid_argument("invalid permutation");
    seen[a] = true;
    l.shape[i] = view_.shape()[a];
    l.strides[i] = view_.strides()[a];
  }
  return bind(storage_, byte_offset(), std::move(l), storage_.access());
}
Tensor Tensor::reshape_view(std::vector<Size> shape) const {
  Layout l{std::move(shape), view_.dtype(), {}};
  if (!inspect(layout(view_)).contiguous ||
      inspect_layout(l).elements != view_.numel())
    throw std::invalid_argument(
        "reshape would require a copy or changes element count");
  return bind(storage_, byte_offset(), std::move(l), storage_.access());
}
Tensor Tensor::broadcast_to(std::vector<Size> shape) const {
  if (shape.size() < view_.ndim())
    throw std::invalid_argument("broadcast rank");
  Layout l{std::move(shape), view_.dtype(), {}};
  l.strides.resize(l.shape.size(), 0);
  for (Size i = 0, j = l.shape.size() - view_.ndim(); i < view_.ndim();
       ++i, ++j) {
    if (view_.shape()[i] == l.shape[j])
      l.strides[j] = view_.strides()[i];
    else if (view_.shape()[i] != 1)
      throw std::invalid_argument("broadcast extent");
  }
  return bind(storage_, byte_offset(), std::move(l), Access::ReadOnly);
}
}  // namespace infini::rt
