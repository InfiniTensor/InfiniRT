#include <aclnnop/aclnn_copy.h>
#include <dlfcn.h>
#include <infini/rt/ascend/data_type_.h>
#include <infini/rt/tensor.h>

#include <memory>
#include <stdexcept>

namespace infini::rt::detail {
namespace {
// Keep runtime-only deployments independent of the optional CANN operator
// package. Retain the handle for the lifetime of its registered kernels.
struct CopyApi {
  void* lib = dlopen("libopapi.so", RTLD_NOW | RTLD_LOCAL);
#define LOAD(name)            \
  decltype(&name) name##_fn = \
      lib ? reinterpret_cast<decltype(&name)>(dlsym(lib, #name)) : nullptr
  LOAD(aclCreateTensor);
  LOAD(aclDestroyTensor);
  LOAD(aclDestroyAclOpExecutor);
  LOAD(aclnnInplaceCopyGetWorkspaceSize);
  LOAD(aclnnInplaceCopy);
#undef LOAD
  bool ready() const {
    return aclCreateTensor_fn && aclDestroyTensor_fn &&
           aclDestroyAclOpExecutor_fn && aclnnInplaceCopyGetWorkspaceSize_fn &&
           aclnnInplaceCopy_fn;
  }
};
constexpr std::size_t max_rank = 8;
bool submit(const CopyApi& api, const Tensor& dst, const Tensor& src,
            runtime::Stream stream) {
  const auto n = src.ndim();
  const auto dtype = src.dtype();
  std::int64_t shape[max_rank], from[max_rank], to[max_rank];
  for (std::size_t i = 0; i < n; ++i) {
    shape[i] = src.shape()[i];
    from[i] = src.strides()[i];
    to[i] = dst.strides()[i];
  }
  auto describe = [&](const Tensor& t, const std::int64_t* strides) {
    const std::int64_t span = t.span_bytes() / t.element_size();
    auto* desc = api.aclCreateTensor_fn(shape, n, ascend::ToAclDtype(dtype),
                                        strides, 0, ACL_FORMAT_ND, &span, 1,
                                        const_cast<void*>(t.data()));
    return std::unique_ptr<aclTensor, decltype(api.aclDestroyTensor_fn)>(
        desc, api.aclDestroyTensor_fn);
  };
  auto input = describe(src, from);
  auto output = describe(dst, to);
  if (!input || !output) return false;

  // Only a workspace-free plan is eligible. No additional allocation or
  // synchronization on the copy stream. Never retry after submission.
  std::uint64_t bytes = 0;
  aclOpExecutor* executor = nullptr;
  auto status = api.aclnnInplaceCopyGetWorkspaceSize_fn(
      output.get(), input.get(), &bytes, &executor);
  if (status || bytes || !executor) {
    if (executor) api.aclDestroyAclOpExecutor_fn(executor);
    return false;
  }
  if (api.aclnnInplaceCopy_fn(nullptr, 0, executor, stream))
    throw std::runtime_error("Ascend strided tensor copy failed");
  return true;
}
}  // namespace

bool try_strided_copy(Tensor& dst, const Tensor& src, std::size_t run,
                      runtime::Stream stream) {
  // Only batch many positive-stride, packed rows. Reversed, broadcast,
  // tiny and higher-rank views keep the generic byte-copy semantics.
  // Unaligned rows can require an ACLNN workspace. Avoid the query on
  // those layouts and when a handful of DMA submissions suffice.
  constexpr std::size_t min_runs = 16, alignment = 32;
  if (src.numel() / run < min_runs || (run * src.element_size()) % alignment)
    return false;
  const auto n = src.ndim();
  if (!n || n > max_rank || src.strides()[n - 1] != 1 ||
      dst.strides()[n - 1] != 1)
    return false;
  const auto dtype = src.dtype();
  if (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16 &&
      dtype != DataType::kFloat32)
    return false;

  for (std::size_t i = 0; i < n; ++i)
    if (src.strides()[i] <= 0 || dst.strides()[i] <= 0) return false;
  static const CopyApi api;
  if (!api.ready()) return false;

  // With gaps on both sides CANN can request a full temporary tensor.
  // Split along the outer axis when this makes each destination dense.
  if (src.is_contiguous() || dst.is_contiguous())
    return submit(api, dst, src, stream);
  std::size_t axis = 0;
  while (axis < n && src.shape()[axis] == 1) ++axis;
  if (axis == n || src.numel() / run / src.shape()[axis] < min_runs)
    return false;
  for (std::size_t i = 0; i < src.shape()[axis]; ++i) {
    auto out = dst.narrow(axis, i, 1);
    if (!i && !out.is_contiguous()) return false;
    if (!submit(api, out, src.narrow(axis, i, 1), stream)) {
      if (!i) return false;
      throw std::runtime_error("Ascend partial strided copy");
    }
  }
  return true;
}
}  // namespace infini::rt::detail
