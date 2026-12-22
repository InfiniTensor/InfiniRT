// Executed separately from performance tests, with no framework source changes.
#include <infini/rt/execution.h>

#include <cstdio>
#ifdef BENCH_LM
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"
#else
#include "core/blob.h"
#include "core/infini_runtime.h"
#endif

namespace rt = infini::rt;
int main() {
  if (!(rt::header_abi == rt::library_abi())) return 1;
  rt::Device d(rt::Device::Type::kNvidia);
  rt::set_runtime_device_type(d.type());
  std::weak_ptr<void> witness;
  const float input[] = {1, 2, 3, 4, 5, 6, 7, 8};
  void* original = nullptr;
  {
#ifdef BENCH_LM
    auto runtime = infinilm::runtime::Runtime::create(d);
    runtime->activate();
    auto owner = runtime->allocateMemory(sizeof(input));
    original = owner->data();
    runtime->memcpyH2D(original, input, sizeof(input), false);
#else
    auto runtime = infini::make_ref<infini::InfiniRuntimeObj>("nvidia", 0);
    auto owner = runtime->allocBlob(sizeof(input));
    original = owner->getPtr<void*>();
    runtime->copyBlobFromCPU(original, input, sizeof(input));
    runtime->sync();
#endif
    witness = owner;
    {
      auto t =
          rt::Tensor::bind(rt::Storage::import(d, original, sizeof(input),
                                               owner, rt::MemoryKind::Device),
                           0, {{2, 4}, rt::DataType::kFloat32});
      auto slice = t.slice(1, 1, 2);
      auto* data = static_cast<const float*>(slice.view().data());
      if (data != static_cast<float*>(original) + 1 ||
          slice.byte_offset() != sizeof(float))
        return 2;
#ifdef BENCH_LM
      auto borrowed = infinilm::runtime::Tensor::strided_from_blob(
          const_cast<float*>(data), {2, 2}, {4, 1}, rt::DataType::kFloat32, d,
          slice.storage().retain());
      if (borrowed->view().data() != data || borrowed->stride(0) != 4) return 3;
#else
      auto sub = infini::make_ref<infini::BlobObj>(owner, sizeof(float),
                                                   6 * sizeof(float));
      if (sub->getPtr<void*>() != data ||
          sub->getStorageId() != owner->getStorageId())
        return 3;
      sub.reset();
#endif
      owner.reset();
      if (witness.expired()) return 4;
      float out[6] = {};
      if (rt::runtime::Memcpy(out, data, sizeof(out),
                              rt::runtime::kMemcpyDeviceToHost) !=
          rt::runtime::kSuccess)
        return 5;
      if (out[0] != 2 || out[1] != 3 || out[4] != 6 || out[5] != 7) return 6;
    }
    if (!witness.expired()) return 7;
  }
  std::puts("storage bridge PASS");
}
