#include "tensor_view.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "layout_contiguity.h"

namespace infini::rt {

TensorView::TensorView(void* data, std::initializer_list<Size> shape,
                       const DataType& dtype, const Device& device,
                       std::initializer_list<Stride> strides)
    : data_{data},
      shape_strides_storage_{shape, strides},
      dtype_{dtype},
      device_{device} {}

TensorView TensorView::operator[](const Index& index) const {
  const ShapeView shape_view = shape();
  const StridesView strides_view = strides();

  if (shape_view.empty() || shape_view.size() != strides_view.size())
    throw std::invalid_argument(
        "index requires matching non-scalar shape and strides");
  const Size i = GetEffectiveIndex(index, shape_view[0]);
  auto p = reinterpret_cast<std::uintptr_t>(data_);
  if (p && i) {
    const auto step = strides_view[0];
    const Size mag = step < 0 ? Size(-(step + 1)) + 1 : Size(step);
    const auto room =
        step < 0 ? p : std::numeric_limits<std::uintptr_t>::max() - p;
    const auto width = element_size();
    if (mag > room / i / width)
      throw std::overflow_error("tensor address overflow");
    const auto delta = i * mag * width;
    p = step < 0 ? p - delta : p + delta;
  }
  return {reinterpret_cast<void*>(p),
          ShapeView{shape_view.data() + 1, shape_view.size() - 1}, dtype_,
          device_,
          StridesView{strides_view.data() + 1, strides_view.size() - 1}};
}

void*& TensorView::data() { return data_; }

const void* TensorView::data() const { return data_; }

const DataType& TensorView::dtype() const { return dtype_; }

const Device& TensorView::device() const { return device_; }

TensorView::Shape TensorView::shape() && {
  const ShapeView view = shape_strides_storage_.shape();

  return Shape{view.begin(), view.end()};
}

TensorView::Shape TensorView::shape() const&& {
  const ShapeView view = shape_strides_storage_.shape();

  return Shape{view.begin(), view.end()};
}

TensorView::Strides TensorView::strides() && {
  const StridesView view = shape_strides_storage_.strides();

  return Strides{view.begin(), view.end()};
}

TensorView::Strides TensorView::strides() const&& {
  const StridesView view = shape_strides_storage_.strides();

  return Strides{view.begin(), view.end()};
}

TensorView::Size TensorView::element_size() const {
  return kDataTypeToSize.at(dtype_);
}

TensorView TensorView::T() const {
  if (ndim() != 2 || strides().size() != 2)
    throw std::invalid_argument("T requires a matrix");
  const ShapeView shape_view = shape();
  const StridesView strides_view = strides();

  return {data_,
          {shape_view[1], shape_view[0]},
          dtype_,
          device_,
          {strides_view[1], strides_view[0]}};
}

std::string TensorView::ToString() const {
  return "tensor(" + ToStringHelper() +
         ", dtype=" + std::string(kDataTypeToDesc.at(dtype_)) + ", device='" +
         device_.ToString() + "')";
}

bool TensorView::HasBroadcastDim() const {
  const ShapeView shape_view = shape();
  const StridesView strides_view = strides();

  if (shape_view.size() != strides_view.size())
    throw std::invalid_argument("shape/stride rank mismatch");
  for (Size i = 0; i < shape_view.size(); ++i) {
    if (shape_view[i] != 1 && strides_view[i] == 0) return true;
  }
  return false;
}

bool TensorView::IsContiguous() const {
  return detail::IsContiguousLayout(shape(), strides());
}

const DataType TensorView::DefaultDataType() { return DataType::kFloat32; }

Device TensorView::DefaultDevice() { return Device{Device::Type::kCpu}; }

std::string TensorView::ToStringHelper() const {
  // A view may describe device memory, a planning placeholder or a
  // zero-sized region. Formatting must never access the payload.
  auto format = [](auto values) {
    std::string result{"["};
    for (Size i = 0; i < values.size(); ++i) {
      if (i) result += ", ";
      result += std::to_string(values[i]);
    }
    return result + "]";
  };
  return "shape=" + format(shape()) + ", strides=" + format(strides());
}

bool TensorView::IsMergeable(TensorView::Size dim_start,
                             TensorView::Size dim_end) const {
  if (dim_start == dim_end) {
    return true;
  }

  for (TensorView::Size i = dim_start; i < dim_end; ++i) {
    if (size(i) == 1 && stride(i) == 0) {
      return false;
    }
    if (stride(i) != size(i + 1) * stride(i + 1)) {
      return false;
    }
  }

  return true;
}

}  // namespace infini::rt
