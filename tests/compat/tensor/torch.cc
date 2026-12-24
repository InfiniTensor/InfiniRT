#include <ATen/ATen.h>

#include <functional>

std::function<void()> torch_alias(void* ptr, int index,
                                  std::shared_ptr<void> owner) {
  auto tensor = at::from_blob(
      ptr, {4, 8}, {8, 1},
      [keep = std::move(owner)](void*) mutable { keep.reset(); },
      at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, index));
  auto view = tensor.transpose(0, 1);
  TORCH_CHECK(view.data_ptr() == ptr && view.stride(1) == 8);
  view.add_(5);
  return [view] { view.mul_(2); };
}
