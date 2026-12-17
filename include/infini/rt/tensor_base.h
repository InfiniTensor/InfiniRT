#ifndef INFINI_RT_TENSOR_BASE_H_
#define INFINI_RT_TENSOR_BASE_H_

#include <infini/rt.h>

namespace infini::rt {

// The derived tensor supplies its first logical element and element strides.
// Keep its storage alive until all consumers of the view have finished.
template <class Derived>
class TensorBase {
 public:
  std::size_t numel() const {
    return tensor_view_detail::Numel(
        static_cast<const Derived&>(*this).shape());
  }

  TensorView as_tensor_view() const& {
    return TensorView{static_cast<const Derived&>(*this)};
  }

  TensorView as_tensor_view() const&& = delete;

 protected:
  TensorBase() = default;
  ~TensorBase() = default;
};

}  // namespace infini::rt

#endif  // INFINI_RT_TENSOR_BASE_H_
