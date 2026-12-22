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
Overlap overlap(const TensorView&, const TensorView&);
bool aligned(const void*, std::size_t alignment) noexcept;

class Tensor {
 public:
  static Tensor empty(Device, Layout, Allocator* = nullptr);
  static Tensor bind(Storage, std::size_t byte_offset, Layout,
                     Access = Access::ReadWrite);
  Tensor slice(std::size_t axis, std::size_t first, std::size_t count,
               std::size_t step = 1) const;
  Tensor permute(const std::vector<std::size_t>& axes) const;
  Tensor reshape_view(std::vector<std::size_t> shape) const;
  Tensor broadcast_to(std::vector<std::size_t> shape) const;
  const TensorView& view() const& {
    require(Access::ReadOnly);
    return view_;
  }
  const TensorView& view() const&& = delete;
  const Storage& storage() const& noexcept { return storage_; }
  const Storage& storage() const&& = delete;
  std::size_t byte_offset() const noexcept;
  void require(Access) const;

 private:
  Tensor(Storage, TensorView);
  Storage storage_;
  TensorView view_;
};
}  // namespace infini::rt
