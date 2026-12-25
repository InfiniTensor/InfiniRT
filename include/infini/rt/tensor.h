#pragma once
#include <infini/rt/storage.h>

#include <vector>

namespace infini::rt {
enum class Overlap { No, Yes, Unknown };
struct Layout {
  std::vector<std::size_t> shape;
  DataType dtype;
  std::vector<std::ptrdiff_t> strides;
  // Zero denotes an ordinary strided layout. Opaque formats require a
  // format-specific consumer and must never be projected as linear strides.
  std::uint64_t format = 0;
};
struct LayoutInfo {
  std::size_t elements;
  std::size_t bytes_before_origin;
  std::size_t span_bytes;
  bool contiguous;
  Overlap internal_overlap;
};
LayoutInfo inspect_layout(const Layout&);
// Validate an external descriptor once at the import boundary. Use bind
// with a Storage to additionally check the backing allocation's bounds.
LayoutInfo inspect_view(const TensorView&);
Overlap overlap(const TensorView&, const TensorView&);
bool aligned(const void*, std::size_t alignment) noexcept;

class Tensor {
 public:
  Tensor(const Tensor&) = default;
  Tensor(Tensor&&) noexcept = default;
  // Rebind the handle. No payload copy, no changes to other aliases.
  Tensor& operator=(Tensor other) noexcept;
  static Tensor empty(Device, Layout, Allocator* = nullptr);
  static Tensor bind(Storage, std::size_t byte_offset, Layout,
                     Access = Access::ReadWrite);
  // A projection can restrict access, never upgrade a read-only binding.
  Tensor read_only() const;
  const void* data() const& { return view().data(); }
  const void* data() const&& = delete;
  void* mutable_data() &;
  // Explicit handoff points. Reuse the returned pointer for this phase.
  const void* data(runtime::Stream reader) const& {
    storage_.record_stream(reader);
    return view_.data();
  }
  const void* data(runtime::Stream) const&& = delete;
  void* mutable_data(runtime::Stream writer) & {
    storage_.record_stream(writer, Access::ReadWrite);
    return view_.data();
  }
  TensorView::ShapeView shape() const& { return view().shape(); }
  TensorView::ShapeView shape() const&& = delete;
  TensorView::StridesView strides() const& { return view().strides(); }
  TensorView::StridesView strides() const&& = delete;
  Device device() const { return view().device(); }
  DataType dtype() const { return view().dtype(); }
  Access access() const { return storage_.access(); }
  std::size_t ndim() const { return view().ndim(); }
  std::size_t numel() const { return view().numel(); }
  std::size_t element_size() const { return view().element_size(); }
  // Logical size excludes holes and may exceed the span for broadcasts.
  std::size_t nbytes() const { return numel() * element_size(); }
  std::size_t span_bytes() const;
  bool is_contiguous() const { return view().IsContiguous(); }

  Tensor narrow(std::size_t axis, std::size_t first, std::size_t count) const {
    return slice(axis, first, count);
  }
  Tensor transpose(std::size_t a, std::size_t b) const;
  Tensor squeeze(std::size_t axis) const;
  Tensor unsqueeze(std::size_t axis) const;
  Tensor slice(std::size_t axis, std::size_t first, std::size_t count,
               std::size_t step = 1) const;
  Tensor permute(const std::vector<std::size_t>& axes) const;
  Tensor reshape_view(std::vector<std::size_t> shape) const;
  Tensor broadcast_to(std::vector<std::size_t> shape) const;
  // Blocking copies order RT-managed device endpoints. External buffers must be
  // ready. Device copies require an explicit, non-capturing stream. Strided
  // copies submit one transfer per common contiguous run. These are not layout
  // conversion kernels.
  void copy_from(const Tensor& source, runtime::Stream stream = nullptr);
  void copy_from(const Tensor& source, const StreamBoundAllocator& a) {
    copy_from(source, a.allocation_stream());
  }
  Tensor clone(StreamBoundAllocator& a) const {
    return clone(&a, a.allocation_stream());
  }
  Tensor contiguous(StreamBoundAllocator& a) const {
    return contiguous(&a, a.allocation_stream());
  }
  Tensor to(Device target, StreamBoundAllocator& a) const {
    return to(target, &a, a.allocation_stream());
  }
  Tensor clone(Allocator* allocator = nullptr,
               runtime::Stream stream = nullptr) const;
  Tensor contiguous(Allocator* allocator = nullptr,
                    runtime::Stream stream = nullptr) const;
  Tensor to(Device target, Allocator* allocator = nullptr,
            runtime::Stream stream = nullptr) const;

  const TensorView& view() const& {
    if (!storage_.valid()) require(Access::ReadOnly);
    return view_;
  }
  const TensorView& view() const&& = delete;
  const Storage& storage() const& noexcept { return storage_; }
  const Storage& storage() const&& = delete;
  std::size_t byte_offset() const noexcept;
  std::size_t byte_offset(const Storage& root) const {
    return storage_.offset_from(root) + byte_offset();
  }
  void require(Access) const;

 private:
  Tensor(Storage, TensorView);
  static Tensor checked_bind(Storage, std::size_t, const Layout&,
                             const LayoutInfo&, Access);
  Tensor derive(TensorView::Shape, TensorView::Strides, std::size_t) const;
  Storage storage_;
  TensorView view_;
};
}  // namespace infini::rt
