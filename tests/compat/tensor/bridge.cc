#include <infini/rt/tensor.h>
#include <infini/rt/device_guard.h>
#include <infini/rt/memory_manager.h>

#include <array>
#include <cstdio>
#include <functional>
#include <stdexcept>

#include "core/blob.h"
#include "core/runtime.h"
#include "core/tensor.h"
#include "runtime/tensor.hpp"

#ifdef TEST_ATEN
std::function<void()> torch_alias(void*, int, std::shared_ptr<void>);
#endif
namespace rt = infini::rt;
namespace r = rt::runtime;
namespace lm = infinilm::runtime;
#define VERIFY(x)                           \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (false)

// InfiniTensor releases the root Blob via RuntimeObj::dealloc.
// This adapter represents exactly one RT allocation. It never frees a raw
// pointer.
class BorrowedRuntime final : public infini::RuntimeObj {
  void* base;
  std::shared_ptr<void> keep;

 public:
  BorrowedRuntime(rt::Tensor& t)
      : RuntimeObj(infini::ExecutionProvider::Infini, t.device().index()),
        base(t.mutable_data()),
        keep(t.storage().retain()) {}
  void run(const infini::Graph&, bool, bool) const override {
    throw std::logic_error("unexpected run");
  }
  void* alloc(size_t) override {
    throw std::logic_error("unexpected allocation");
  }
  void dealloc(void* p) override {
    VERIFY(p == base && keep);
    keep.reset();
  }
  void copyBlobFromCPU(void* p, const void* q, size_t n) const override {
    VERIFY(r::Memcpy(p, q, n, r::kMemcpyHostToDevice) == r::kSuccess);
  }
  void copyBlobToCPU(void* p, const void* q, size_t n) const override {
    VERIFY(r::Memcpy(p, q, n, r::kMemcpyDeviceToHost) == r::kSuccess);
  }
  void copyBlobInsideRuntime(void*, const void*, size_t) const override {
    throw std::logic_error("unexpected copy");
  }
  std::string toString() const override { return "RT borrowed allocation"; }
};

int main() {
  rt::Device d(r::generated_detail::kDefaultDeviceType);
  rt::DeviceGuard guard(d.type(), d.index(), true);
  rt::MemoryManager m(d, {rt::MemoryPoolPolicy::Arena, 1 << 20});
  r::Stream s{};
  VERIFY(r::StreamCreate(&s) == r::kSuccess);
  auto maker = m.bind("producer", s);
  infini::Tensor alias;
  lm::Tensor lm_view;
  std::array<float, 32> pattern{}, out{};
  for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = float(i);
  float bias = 0;
#ifdef TEST_ATEN
  std::function<void()> twice;
#endif
  {
    auto t = rt::Tensor::empty(d, {{6, 8}, rt::DataType::kFloat32, {}}, &maker);
    auto mid = t.narrow(0, 1, 4);
    auto base = lm::Tensor::strided_from_blob(
        t.mutable_data(), {6, 8}, {8, 1}, t.dtype(), d, t.storage().retain());
    lm_view = base->narrow({{0, 1, 4}});
    auto tr = lm_view->permute({1, 0});
    auto v = mid.transpose(0, 1);
    VERIFY(tr->data() == v.data() && tr->stride(0) == v.strides()[0] &&
           tr->stride(1) == v.strides()[1]);
    auto runtime = std::make_shared<BorrowedRuntime>(t);
    auto blob = infini::make_ref<infini::BlobObj>(runtime, t.mutable_data(),
                                                  t.nbytes());
    auto sub = infini::make_ref<infini::BlobObj>(blob, mid.byte_offset(),
                                                 mid.nbytes());
    VERIFY(sub->getStorageOffset() == 32 &&
           sub->getStorageId() == blob->getStorageId());
    alias = infini::make_ref<infini::TensorObj>(
        infini::Shape{4, 8}, infini::DataType::Float32, runtime);
    alias->setDataBlob(sub);
    VERIFY(alias->getRawDataPtr<void*>() == mid.data() &&
           mid.data() == lm_view->data());
    VERIFY(r::Memcpy(lm_view->data(), pattern.data(), mid.nbytes(),
                     r::kMemcpyHostToDevice) == r::kSuccess);
#ifdef TEST_ATEN
    VERIFY(r::DeviceSynchronize() == r::kSuccess);
    twice = torch_alias(mid.mutable_data(), d.index(), mid.storage().retain());
    VERIFY(r::DeviceSynchronize() == r::kSuccess);
    bias = 5;
#endif
  }
  m.trim();
  VERIFY(maker.stats().live_bytes == 192);
  alias->copyout(out.data(), sizeof(out));
  for (size_t i = 0; i < out.size(); ++i) VERIFY(out[i] == pattern[i] + bias);
  alias->copyin(pattern.data(), sizeof(pattern));
  alias.reset();
  float factor = 1;
#ifdef TEST_ATEN
  VERIFY(r::DeviceSynchronize() == r::kSuccess);
  twice();
  VERIFY(r::DeviceSynchronize() == r::kSuccess);
  twice = {};
  factor = 2;
#endif
  VERIFY(maker.stats().live_bytes == 192);
  VERIFY(r::Memcpy(out.data(), lm_view->data(), sizeof(out),
                   r::kMemcpyDeviceToHost) == r::kSuccess);
  for (size_t i = 0; i < out.size(); ++i) VERIFY(out[i] == pattern[i] * factor);
  lm_view.reset();
  VERIFY(!maker.stats().live_bytes && !m.stats().active_allocations);
  m.retire_stream(s);
  m.trim();
  VERIFY(m.stats().largest_free == (1 << 20));
  VERIFY(r::StreamDestroy(s) == r::kSuccess);
  std::printf("BRIDGE_OK InfiniLM InfiniTensor torch=%d offset=32 live=0\n",
              int(bias != 0));
}
