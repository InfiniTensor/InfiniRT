#include <infini/rt/execution.h>
#include <infini/rt/tensor.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "capture_scope.h"
#include "device_scope.h"
#include "event_ops.h"
#include "explicit_stream.h"
#include "extension_capabilities.h"
#include "layout_contiguity.h"
#include "memory_policy.h"
#include "native_memory.h"
#include "reclamation.h"
#include "stream_dependency.h"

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
  const auto* size = kDataTypeToSize.find(dtype);
  if (!size) throw std::invalid_argument("invalid data type");
  return *size;
}
uintptr_t address(const void* p) { return reinterpret_cast<uintptr_t>(p); }
void validate_range(Size cap, Size offset, Size bytes) {
  if (offset > cap || bytes > cap - offset)
    throw std::out_of_range("storage bounds");
}

LayoutInfo inspect(TensorView::ShapeView shape, DataType dtype,
                   TensorView::StridesView strides) {
  auto bytes = width(dtype);
  if (std::find(shape.begin(), shape.end(), 0) != shape.end())
    return {0, 0, 0, true, Overlap::No};
  Size before = 0, after = 0, count = 1;
  const bool contiguous = detail::IsContiguousLayout(shape, strides);
  if (contiguous) {
    for (auto n : shape) count = mul(count, n);
    return {count, 0, mul(count, bytes), true, Overlap::No};
  }
  TensorView::Shape axes;
  for (Size i = shape.size(); i-- > 0;) {
    const Size n = shape[i];
    if (n == 1) continue;
    Stride s = strides[i];
    count = mul(count, n);
    auto& side = s < 0 ? before : after;
    side = add(side, mul(n - 1, magnitude(s)));
    axes.push_back(i);
  }
  (void)mul(count, bytes);
  std::sort(axes.begin(), axes.end(), [&](Size a, Size b) {
    return magnitude(strides[a]) < magnitude(strides[b]);
  });
  Size extent = 1;
  Overlap alias = Overlap::No;
  for (auto i : axes) {
    auto stride = magnitude(strides[i]);
    auto n = shape[i];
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
template <class Steps>
Size dense_strides(const std::vector<Size>& dims, Steps& steps) {
  Size count = 1;
  for (Size i = dims.size(); i-- > 0;) {
    steps[i] = static_cast<Stride>(count);
    count = mul(count, dims[i]);
  }
  return count;
}

LayoutInfo normalize(Layout& l) {
  if (l.format)
    throw std::invalid_argument("opaque format cannot be viewed as strided");
  if (l.strides.empty()) {
    l.strides.resize(l.shape.size());
    auto n = dense_strides(l.shape, l.strides);
    return {n, 0, mul(n, width(l.dtype)), true, Overlap::No};
  }
  if (l.shape.size() != l.strides.size())
    throw std::invalid_argument("stride rank mismatch");
  return inspect({l.shape.data(), l.shape.size()}, l.dtype,
                 {l.strides.data(), l.strides.size()});
}

LayoutInfo inspect(const TensorView& v) {
  return inspect(v.shape(), v.dtype(), v.strides());
}

// Only unbound device storage needs this state, and only after a caller
// explicitly names a stream. All regions and views share the same owner.
struct DefaultAccess {
  std::mutex mutex;
  runtime::Stream writer{};
  std::vector<runtime::Stream> readers;
};

struct DeviceAllocation : detail::ReadyStorage {
  std::atomic<DefaultAccess*> access{nullptr};
  ~DeviceAllocation() { delete access.load(std::memory_order_relaxed); }

  struct Owner {
    DeviceAllocation* allocation;
    void operator()(DeviceAllocation* p) const noexcept { release(p); }
  };

  void order(runtime::Stream target, Access mode) {
    if (detail::managed_capture_active())
      throw std::logic_error("stream access during capture");
    const auto d = context.device;
    detail::DeviceScope guard(d.type(), d.index(), true);
    // These three supported operations are backend-wide. Do not probe
    // unrelated per-device attributes on each handoff.
    static const auto caps = runtime::GetExtensionCapabilities();
    auto validate = [&](runtime::Stream s) {
      if (caps.current_context || caps.stream_context) {
        const auto current = runtime::PoolContext(s);
        if (!current.valid() || current.device != d ||
            current.context != context.context)
          throw std::invalid_argument("foreign storage context");
      }
      if (caps.capture_query) {
        runtime::CaptureState capture;
        detail::Check(runtime::StreamGetCaptureState(s, &capture),
                      "query storage stream capture");
        if (capture != runtime::CaptureState::Detached)
          throw std::logic_error("stream access during capture");
      }
    };
    validate(target);
    auto* state = access.load(std::memory_order_acquire);
    if (!state) {
      auto first = std::make_unique<DefaultAccess>();
      if (access.compare_exchange_strong(state, first.get()))
        state = first.release();
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    auto& readers = state->readers;
    auto after = [&](runtime::Stream s) {
      if (!s || s == target) return;
      validate(s);
      detail::OrderAfter(target, s, caps.stream_query);
    };
    if (mode == Access::ReadOnly) {
      if (target == state->writer ||
          std::find(readers.begin(), readers.end(), target) != readers.end())
        return;
      after(state->writer);
      readers.push_back(target);
    } else {
      after(state->writer);
      for (auto s : readers) after(s);
      readers.clear();
      state->writer = target;
    }
  }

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
    // One queue completion does not prove that all registered readers
    // have finished. Keep such owners out of the completion-only cache.
    if (allocation->access.load(std::memory_order_acquire)) {
      if (!detail::Reclaimer::Scope::defer(
              allocation, allocation->context.device, allocation->capacity))
        reclaim(allocation);
      return;
    }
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
        else if (owner.matches(current)) {
          // Pooled synchronous release already fences unknown stream users.
          status = runtime::kSuccess;
          if (allocation->access.load(std::memory_order_relaxed) &&
              detail::DefaultMemoryOptions(d.type()).policy ==
                  MemoryPoolPolicy::Direct)
            status = runtime::DeviceSynchronize();
          if (status == runtime::kSuccess)
            status = runtime::ReleaseStorage(allocation->address, attempted);
        }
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
  return normalize(l);
}
LayoutInfo inspect_view(const TensorView& v) {
  if (v.device().index() < 0 ||
      static_cast<unsigned>(v.device().type()) >=
          static_cast<unsigned>(Device::Type::kCount) ||
      (v.device().type() == Device::Type::kCpu && v.device().index() != 0))
    throw std::invalid_argument("invalid tensor device");
  if (v.ndim() != v.strides().size())
    throw std::invalid_argument("stride rank mismatch");
  auto info = inspect(v);
  if (!info.elements) return info;
  if (!v.data() || !aligned(v.data(), width(v.dtype())))
    throw std::invalid_argument("null or misaligned tensor address");
  auto p = address(v.data());
  if (p <= info.bytes_before_origin ||
      info.span_bytes > UINTPTR_MAX - (p - info.bytes_before_origin))
    throw std::out_of_range("tensor address overflow");
  return info;
}

bool aligned(const void* p, Size n) noexcept {
  return n && address(p) % n == 0;
}

Overlap overlap(const TensorView& a, const TensorView& b) {
  if (a.ndim() != a.strides().size() || b.ndim() != b.strides().size())
    throw std::invalid_argument("stride rank mismatch");
  auto x = inspect(a), y = inspect(b);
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
  if ((kind != MemoryKind::Device && kind != MemoryKind::Host &&
       kind != MemoryKind::PinnedHost) ||
      (a != Access::ReadOnly && a != Access::ReadWrite))
    throw std::invalid_argument("invalid storage kind or access");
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
      accelerator &&
      detail::DefaultMemoryOptions(d.type()).policy == MemoryPoolPolicy::Direct;
  if (direct)
    recycled = static_cast<DeviceAllocation*>(
        detail::Reclaimer::take(runtime::AllocationContext(d), n));
  auto* block = recycled ? recycled : new DeviceAllocation(d);
  std::shared_ptr<DeviceAllocation> allocation(block,
                                               DeviceAllocation::Owner{block});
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
void Storage::order_default(runtime::Stream stream, Access mode) const {
  if (!try_order_default(stream, mode))
    throw std::invalid_argument("stream access requires a stream-aware owner");
}
bool Storage::try_order_default(runtime::Stream stream, Access mode) const {
  auto* owner = std::get_deleter<DeviceAllocation::Owner>(owner_);
  if (!owner) return check_single_stream(stream);
  if (owner->allocation->context.device != device_)
    throw std::invalid_argument("foreign allocation device");
  auto& allocation = *owner->allocation;
  const auto base = address(allocation.address);
  if (address(base_) < base)
    throw std::invalid_argument("storage outside default allocation");
  validate_range(allocation.capacity, address(base_) - base, bytes_);
  allocation.order(stream, mode);
  return true;
}

Size Storage::offset_from(const Storage& parent) const {
  if (!valid() || !parent.valid() || id_ != parent.id_ ||
      address(base_) < address(parent.base_))
    throw std::invalid_argument("unrelated storage region");
  const Size offset = address(base_) - address(parent.base_);
  validate_range(parent.bytes_, offset, bytes_);
  return offset;
}

Storage Storage::region(Size offset, Size n) const {
  if (!valid()) throw std::invalid_argument("empty storage owner");
  validate_range(bytes_, offset, n);
  Storage result = *this;
  result.base_ = reinterpret_cast<void*>(address(base_) + offset);
  result.bytes_ = n;
  return result;
}

// Only for validated bindings and derived views. Construct the descriptor
// in place: moving an inline TensorView would copy its metadata again.
template <class Shape, class Strides>
Tensor::Tensor(Storage s, Size offset, DataType type, Shape&& dims,
               Strides&& steps)
    : storage_(std::move(s)),
      view_(reinterpret_cast<void*>(address(storage_.data()) + offset),
            std::forward<Shape>(dims), type, storage_.device(),
            std::forward<Strides>(steps)) {}
Tensor& Tensor::operator=(Tensor other) noexcept {
  // TensorView has immutable dtype. Prepare the complete replacement before
  // releasing the old owner, including for self-assignment and subviews.
  static_assert(std::is_nothrow_move_constructible_v<TensorView>);
  std::swap(storage_, other.storage_);
  view_.~TensorView();
  ::new (static_cast<void*>(&view_)) TensorView(std::move(other.view_));
  return *this;
}

Tensor Tensor::bind(Storage s, Size offset, Layout l, Access access) {
  auto info = normalize(l);
  return checked_bind(std::move(s), offset, l, info, access);
}
Tensor Tensor::checked_bind(Storage s, Size offset, const Layout& l,
                            const LayoutInfo& info, Access access) {
  if (!s.valid()) throw std::invalid_argument("empty storage owner");
  if (access != Access::ReadOnly && access != Access::ReadWrite)
    throw std::invalid_argument("invalid tensor access");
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
  return Tensor(std::move(s), offset, l.dtype, l.shape, l.strides);
}
Tensor Tensor::empty(Device d, Layout l, Allocator* a) {
  auto info = normalize(l);
  if (info.internal_overlap != Overlap::No)
    throw std::invalid_argument("ambiguous output layout");
  auto s = a ? a->allocate(d, info.span_bytes)
             : Storage::allocate(d, info.span_bytes);
  if (s.device() != d) throw std::invalid_argument("wrong allocator device");
  return checked_bind(std::move(s), info.bytes_before_origin, l, info,
                      Access::ReadWrite);
}
Size Tensor::byte_offset() const noexcept {
  return address(view_.data()) - address(storage_.data());
}
void Tensor::require(Access a) const {
  if (!storage_.valid()) throw std::invalid_argument("moved-from tensor");
  if (a != Access::ReadOnly && a != Access::ReadWrite)
    throw std::invalid_argument("invalid tensor access");
  if (a == Access::ReadWrite && storage_.access() != a)
    throw std::invalid_argument("read-only tensor");
}
Tensor Tensor::read_only() const {
  require(Access::ReadOnly);
  auto result = *this;
  result.storage_.access_ = Access::ReadOnly;
  return result;
}

void* Tensor::mutable_data() & {
  require(Access::ReadWrite);
  return view_.data();
}

Size Tensor::span_bytes() const {
  if (!numel()) return 0;
  Size extent = 1;
  for (Size i = 0; i < ndim(); ++i)
    if (shape()[i] > 1) extent += (shape()[i] - 1) * magnitude(strides()[i]);
  return extent * element_size();
}

Tensor Tensor::slice(Size axis, Size first, Size count, Size step) const {
  const auto& source = view();
  if (axis >= source.ndim()) throw std::out_of_range("invalid slice axis");
  TensorView::Shape dims(source.shape());
  TensorView::Strides steps(source.strides());
  Size n = dims[axis];
  if (!step || first > n ||
      (count && (first == n || count - 1 > (n - 1 - first) / step)))
    throw std::out_of_range("invalid slice");
  auto s = steps[axis];
  dims[axis] = count;
  if (count > 1 && step != 1) {
    auto stride = static_cast<Stride>(mul(magnitude(s), step));
    steps[axis] = s < 0 ? -stride : stride;
  }
  auto offset = byte_offset();
  if (count && first && source.numel()) {
    auto delta = mul(mul(first, magnitude(s)), source.element_size());
    offset = s < 0 ? offset - delta : offset + delta;
  }
  return Tensor(storage_, offset, dtype(), std::move(dims), std::move(steps));
}

Tensor Tensor::transpose(Size a, Size b) const {
  if (a >= ndim() || b >= ndim()) throw std::out_of_range("transpose axis");
  TensorView::Shape dims(shape());
  TensorView::Strides steps(strides());
  std::swap(dims[a], dims[b]);
  std::swap(steps[a], steps[b]);
  return Tensor(storage_, byte_offset(), dtype(), std::move(dims),
                std::move(steps));
}

Tensor Tensor::permute(const std::vector<Size>& axes) const {
  const auto& source = view();
  const auto rank = source.ndim();
  if (axes.size() != rank) throw std::invalid_argument("axis rank");
  TensorView::Shape dims(rank);
  TensorView::Strides steps(rank);
  TensorView::Shape seen(rank, 0);
  for (Size i = 0; i < axes.size(); ++i) {
    auto a = axes[i];
    if (a >= axes.size() || seen[a]++)
      throw std::invalid_argument("invalid permutation");
    dims[i] = source.shape()[a];
    steps[i] = source.strides()[a];
  }
  return Tensor(storage_, byte_offset(), dtype(), std::move(dims),
                std::move(steps));
}

Tensor Tensor::squeeze(Size axis) const {
  if (axis >= ndim()) throw std::out_of_range("squeeze axis");
  if (shape()[axis] != 1) throw std::invalid_argument("non-singleton axis");
  TensorView::Shape dims;
  TensorView::Strides steps;
  for (Size i = 0; i < ndim(); ++i) {
    if (i == axis) continue;
    dims.push_back(shape()[i]);
    steps.push_back(strides()[i]);
  }
  return Tensor(storage_, byte_offset(), dtype(), std::move(dims),
                std::move(steps));
}

Tensor Tensor::unsqueeze(Size axis) const {
  if (axis > ndim()) throw std::out_of_range("unsqueeze axis");
  TensorView::Shape dims;
  TensorView::Strides steps;
  for (Size i = 0; i <= ndim(); ++i) {
    if (i == axis) {
      dims.push_back(1);
      // Singleton stride never participates in addressing.
      Stride s = 1;
      if (i < ndim() && strides()[i] >= 0 &&
          (!shape()[i] || Size(strides()[i]) <= limit / shape()[i]))
        s = static_cast<Stride>(shape()[i] * Size(strides()[i]));
      steps.push_back(s);
    }
    if (i < ndim()) {
      dims.push_back(shape()[i]);
      steps.push_back(strides()[i]);
    }
  }
  return Tensor(storage_, byte_offset(), dtype(), std::move(dims),
                std::move(steps));
}

Tensor Tensor::reshape_view(std::vector<Size> dims) const {
  // Match each run of regularly spaced elements to whole output axes.
  // A reshape may split a run but cannot cross a gap or transpose boundary.
  const auto& source = view();
  // dense_strides writes every element, including across zero extents.
  constexpr auto capacity = tensor_view_detail::kInlineMetadataCapacity;
  Stride local[capacity];
  TensorView::Strides heap(dims.size() > capacity ? dims.size() : 0);
  auto* result = dims.size() <= capacity ? local : heap.data();
  const auto count = dense_strides(dims, result);
  if (count != source.numel())
    throw std::invalid_argument("reshape element count");
  if (count > 1 && !source.IsContiguous()) {
    const auto old = source.shape();
    const auto step = source.strides();
    Size end = dims.size();
    for (Size i = old.size(); i > 0;) {
      if (old[--i] == 1) continue;
      const Stride base = step[i];
      Size run = old[i];
      while (i > 0) {
        if (old[i - 1] != 1) {
          if (magnitude(base) > limit / run ||
              step[i - 1] != base * static_cast<Stride>(run))
            break;
          run = mul(run, old[i - 1]);
        }
        --i;
      }
      Size used = 1;
      while (end && (used < run || dims[end - 1] == 1)) {
        --end;
        if (magnitude(base) <= limit / used)
          result[end] = base * static_cast<Stride>(used);
        else if (dims[end] != 1)
          throw std::length_error("reshape stride overflow");
        used = mul(used, dims[end]);
      }
      if (used != run) throw std::invalid_argument("reshape requires a copy");
    }
  }
  return Tensor(storage_, byte_offset(), source.dtype(),
                TensorView::ShapeView{dims.data(), dims.size()},
                TensorView::StridesView{result, dims.size()});
}

Tensor Tensor::broadcast_to(std::vector<Size> dims) const {
  if (dims.size() < ndim()) throw std::invalid_argument("broadcast rank");
  TensorView::Strides steps(dims.size(), 0);
  for (Size i = 0, j = dims.size() - ndim(); i < ndim(); ++i, ++j) {
    if (shape()[i] == dims[j])
      steps[j] = strides()[i];
    else if (shape()[i] != 1)
      throw std::invalid_argument("broadcast extent");
  }
  if (std::find(dims.begin(), dims.end(), 0) == dims.end()) {
    Size bytes = element_size();
    for (auto n : dims) bytes = mul(bytes, n);
  }
  auto result = Tensor(storage_, byte_offset(), dtype(),
                       TensorView::Shape(dims), std::move(steps));
  result.storage_.access_ = Access::ReadOnly;
  return result;
}

#ifdef INFINI_RT_HAS_STRIDED_COPY
namespace detail {
bool try_strided_copy(Tensor&, const Tensor&, Size, runtime::Stream);
}
#endif

// Iterate maximal contiguous suffixes. Host code also handles reverse and
// broadcast input. No temporary tensor, host staging or implicit dtype cast.
namespace {
template <class Copy,
          class Native = runtime::generated_detail::DefaultErrorRuntime>
void copy_runs(Tensor& dst, const Tensor& src, Copy copy,
               runtime::Stream device_stream = nullptr) {
  auto dims = src.shape();
  auto a = dst.strides(), b = src.strides();
  Size rank = dims.size(), run = 1;
  while (rank) {
    auto i = rank - 1;
    if (dims[i] != 1 && (a[i] != Stride(run) || b[i] != Stride(run))) break;
    run *= dims[i];
    --rank;
  }
  auto* out = static_cast<std::byte*>(dst.mutable_data());
  auto* in = static_cast<const std::byte*>(src.data());
  auto width = Stride(src.element_size());
  const Size bytes = run * width;
  if (!rank) {
    copy(out, in, bytes);
    return;
  }

#ifdef INFINI_RT_HAS_STRIDED_COPY
  if (device_stream && detail::try_strided_copy(dst, src, run, device_stream))
    return;
#endif

  // Batch the longest eligible device axis. For [tokens, heads, width]
  // this can reduce a whole KV transpose to one transfer per head.
  constexpr bool pitched =
      !std::is_null_pointer_v<decltype(Native::Memcpy2DAsync)>;
  Size inner = rank - 1;
  Size batch = 0;
  if constexpr (pitched) {
    if (device_stream) {
      // Amortize setup for short, unaligned rows and stay within signed
      // 32-bit SDK pitch limits. Strides are in elements, pitches in bytes.
      constexpr Size min_rows = 4;
      constexpr auto max_dim = std::numeric_limits<int>::max();
      const auto valid = [&](Stride s) {
        return s >= Stride(run) && s <= max_dim / width;
      };
      for (Size i = rank; i-- > 0;) {
        if (dims[i] >= min_rows && dims[i] > batch && dims[i] <= max_dim &&
            valid(a[i]) && valid(b[i])) {
          inner = i;
          batch = dims[i];
        }
      }
    }
  }
  const Size rows = dims[inner];
  const Size groups = src.numel() / (run * rows);
  for (Size k = 0; k < groups; ++k) {
    Stride x = 0, y = 0;
    Size q = k;
    for (Size i = rank; i-- > 0;) {
      if (i == inner) continue;
      auto index = Stride(q % dims[i]);
      q /= dims[i];
      x += index * a[i];
      y += index * b[i];
    }
    if constexpr (pitched) {
      if (batch) {
        detail::Check(
            Native::Memcpy2DAsync(out + x * width, a[inner] * width,
                                  in + y * width, b[inner] * width, bytes, rows,
                                  Native::kMemcpyDeviceToDevice, device_stream),
            "tensor device copy");
        continue;
      }
    }
    for (Size j = 0; j < rows; ++j) {
      const auto row = static_cast<Stride>(j);
      copy(out + (x + row * a[inner]) * width,
           in + (y + row * b[inner]) * width, bytes);
    }
  }
}
}  // namespace

void Tensor::copy_from(const Tensor& src, runtime::Stream stream) {
  require(Access::ReadWrite);
  if (dtype() != src.dtype() || shape() != src.shape())
    throw std::invalid_argument("copy requires identical shape and dtype");
  if (!numel()) return;
  auto d = device(), from = src.device();
  if (d == from) {
    if (data() == src.data() && strides() == src.strides()) return;
    if (overlap(view(), src.view()) != Overlap::No)
      throw std::invalid_argument("potentially overlapping tensor copy");
  }
  const bool host_dst = d.type() == Device::Type::kCpu;
  const bool host_src = from.type() == Device::Type::kCpu;
  if (host_dst && host_src) {
    copy_runs(*this, src, std::memcpy);
    return;
  }
  if (d != from && !host_dst && !host_src)
    throw std::invalid_argument("peer transfer is not a tensor view copy");
  auto dev = host_dst ? from : d;
  detail::RequireExplicitStream(dev, stream);
  detail::DeviceScope guard(dev.type(), dev.index(), true);
  if (detail::managed_capture_active())
    throw std::logic_error("blocking copy during graph capture");
  CompletionQueue queue({dev, stream, 1});
  Resources holds;
  holds.hold(storage_.retain());
  holds.hold(src.storage().retain());
  queue.submit(std::move(holds), [&] {
    // Order once per endpoint, never per run. A host endpoint is ready by
    // caller contract. Cross-device dependencies require a separate API.
    const auto& context = queue.copy_context();
    if (!host_src)
      src.storage_.record_access(stream, Access::ReadOnly, &context);
    if (!host_dst) storage_.record_access(stream, Access::ReadWrite, &context);
    // A pageable host allocation is not a legal async endpoint on every
    // backend. Finish preceding work and use the blocking transfer API.
    if (host_dst || host_src)
      detail::Check(runtime::StreamSynchronize(stream), "prepare host copy");
    auto transfer = [&](void* dst, const void* in, Size n) {
      if (host_dst || host_src)
        detail::Check(runtime::Memcpy(dst, in, n,
                                      host_dst ? runtime::kMemcpyDeviceToHost
                                               : runtime::kMemcpyHostToDevice),
                      "tensor host copy");
      else
        detail::Check(runtime::MemcpyAsync(
                          dst, in, n, runtime::kMemcpyDeviceToDevice, stream),
                      "tensor device copy");
    };
    copy_runs(*this, src, transfer, host_dst || host_src ? nullptr : stream);
  });
  queue.drain();
}

Tensor Tensor::clone(Allocator* allocator, runtime::Stream stream) const {
  if (device().type() != Device::Type::kCpu) {
    detail::RequireExplicitStream(device(), stream);
    if (auto* bound = dynamic_cast<StreamBoundAllocator*>(allocator);
        bound && bound->allocation_stream() != stream)
      throw std::invalid_argument("tensor allocation stream mismatch");
  }
  auto result = empty(device(), {{shape().begin(), shape().end()}, dtype(), {}},
                      allocator);
  result.copy_from(*this, stream);
  return result;
}

Tensor Tensor::contiguous(Allocator* allocator, runtime::Stream stream) const {
  return is_contiguous() ? *this : clone(allocator, stream);
}

Tensor Tensor::to(Device target, Allocator* allocator,
                  runtime::Stream stream) const {
  if (target == device()) return *this;
  if (target.type() != Device::Type::kCpu) {
    if (device().type() != Device::Type::kCpu)
      throw std::invalid_argument("peer transfer unsupported");
    detail::RequireExplicitStream(target, stream);
    if (auto* bound = dynamic_cast<StreamBoundAllocator*>(allocator);
        bound && bound->allocation_stream() != stream)
      throw std::invalid_argument("tensor allocation stream mismatch");
  }
  auto result =
      empty(target, {{shape().begin(), shape().end()}, dtype(), {}}, allocator);
  result.copy_from(*this, stream);
  return result;
}
}  // namespace infini::rt
