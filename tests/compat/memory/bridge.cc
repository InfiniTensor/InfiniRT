// Memory-only PrivateUse1 backend for the integration test. The registered
// guard borrows a single stream. No emulation of training kernels.
#include <infini/rt/device_guard.h>
#include <infini/rt/multistream_memory_pool.h>
#ifndef INFINIRT_MODERN_BRIDGE
#include <infini/rt/reusable_memory_pool.h>
#endif
#ifndef INFINIRT_BASELINE
#include <infini/rt/memory_manager.h>
#endif
#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/tensor.h"
#include "runtime/memory.hpp"

namespace {
namespace rt = infini::rt;
namespace r = infini::rt::runtime;
namespace train = infini_train;
namespace core = infini_train::core;
using Device = train::Device;
using Memory = infinilm::runtime::Memory;
void require(bool ok) {
  if (!ok) throw std::runtime_error("framework memory invariant");
}
void check(r::Error e) { require(e == r::kSuccess); }

struct TrainGuard final : core::DeviceGuardImpl {
  mutable core::Stream stream;
#ifdef INFINIRT_BASELINE
  rt::MultiStreamMemoryPool* pool = nullptr;
  r::Stream native{};
#else
  rt::MemoryClient* client = nullptr;
#endif
  Device GetDevice() const override { return {Type(), 0}; }
  Device::DeviceType Type() const override {
    return Device::DeviceType::kPrivateUse1;
  }
  void SetDevice(Device d) const override { require(d == GetDevice()); }
  core::Stream* GetStream(Device d) const override {
    require(d == GetDevice());
    return &stream;
  }
  void MallocAsync(void** p, size_t n, core::Stream* s) override {
    require(s == &stream);
#ifdef INFINIRT_BASELINE
    *p = pool->allocate(n, native);
#else
    *p = client->allocate_raw(n);
#endif
  }
  void FreeAsync(void* p, core::Stream* s) override {
    require(s == &stream);
#ifdef INFINIRT_BASELINE
    pool->release(static_cast<std::byte*>(p));
#else
    client->release(p);
#endif
  }
  void Malloc(void**, size_t) override {
    throw std::logic_error("unexpected synchronous allocation");
  }
  void Free(void*) override {
    throw std::logic_error("unexpected synchronous free");
  }
  void Memcpy(void*, const void*, size_t, core::MemcpyKind) override {
    throw std::logic_error("unexpected training copy");
  }
};

void run(rt::Device d, r::Stream s) {
  constexpr size_t block = 65536;
  rt::MemoryPoolOptions config;
  config.capacity_bytes = 3 * block;
  config.alignment_bytes = 4096;
  config.reuse = rt::StreamReuse::AllowHandoff;
  auto impl = std::make_unique<TrainGuard>();
  auto* bridge = impl.get();
  const Device td = impl->GetDevice();
#ifdef INFINIRT_BASELINE
  rt::MultiStreamMemoryPool manager(d, config);
  impl->pool = &manager;
  impl->native = s;
#else
  rt::MemoryManager manager(d, config);
  auto client = manager.bind("InfiniTrain", s);
  impl->client = &client;
#endif
  core::DeviceGuardImplRegistry::Instance().Register(td.type(),
                                                     std::move(impl));
#ifdef INFINIRT_MODERN_BRIDGE
  r::Stream lm_stream{};
  check(r::StreamCreate(&lm_stream));
  auto lm_client = manager.bind("InfiniLM", lm_stream);
  auto lm = [&](size_t n) {
    auto keep = lm_client.allocate_shared(n);
    auto* p = keep.get();
    return std::make_shared<Memory>(
        p, n, d, [keep = std::move(keep)](std::byte*) mutable { keep.reset(); },
        false, true);
  };
#else
  auto pool = std::make_shared<rt::ReusableMemoryPool>(d);
  auto lm_stream = pool->stream();
  auto lm = [&](size_t n) {
    auto* p = pool->allocate(n);
    try {
      return std::make_shared<Memory>(
          p, n, d, [pool](std::byte* ptr) { pool->deallocate(ptr); }, false,
          true);
    } catch (...) {
      pool->deallocate(p);
      throw;
    }
  };
#endif
  auto tensor = [&](size_t n) {
    return std::make_unique<train::Tensor>(
        std::vector<int64_t>{static_cast<int64_t>(n / 4)},
        train::DataType::kFLOAT32, td);
  };
  auto reservation = manager.stats().device_reserved_bytes;
  auto left = lm(block);
  auto* base = left->data();
  auto mid = tensor(block);
  auto right = lm(block);
  require(reinterpret_cast<uintptr_t>(base) % 4096 == 0 &&
          mid->DataPtr() == base + block && right->data() == base + 2 * block);
  require(manager.stats().active_allocations == 3);
  check(r::MemsetAsync(mid->DataPtr(), 37, block, s));
  auto view = std::make_unique<train::Tensor>(*mid, 4, std::vector<int64_t>{2});
  mid.reset();
  left.reset();
  right.reset();
  require(manager.stats().active_allocations == 1);
  check(r::StreamSynchronize(s));
  unsigned char value = 0;
  check(r::Memcpy(&value, view->DataPtr(), 1, r::kMemcpyDeviceToHost));
  require(value == 37);
  view.reset();
  require(manager.stats().largest_free == 3 * block);
  auto all = lm(3 * block);
  require(all->data() == base);
  check(r::MemsetAsync(base, 71, 3 * block, lm_stream));
  all.reset();
  auto train_all = tensor(3 * block);
  require(train_all->DataPtr() == base);
  check(r::StreamSynchronize(s));
  check(r::Memcpy(&value, base + block, 1, r::kMemcpyDeviceToHost));
  require(value == 71);
  train_all.reset();
  void* parameter = nullptr;
  check(r::Malloc(&parameter, block));
  {
    auto a = tensor(block);
    auto b = lm(block);
    require(manager.stats().active_allocations == 3);
    require(manager.stats().device_reserved_bytes == reservation);
  }
  check(r::Free(parameter));
  check(r::ReleaseMemoryPool());
  require(!manager.stats().active_allocations);
  std::puts(
      "PASS InfiniLM Memory + InfiniTrain TensorBuffer + runtime::Malloc");
  auto loop = [&](int count) {
    for (int i = 0; i < count; ++i) {
      auto m = lm(block);
      auto t = tensor(block);
      if (m->data() == t->DataPtr()) throw std::logic_error("overlap");
    }
  };
  loop(512);
  for (int i = 0; i < 5; ++i) {
    auto start = std::chrono::steady_clock::now();
    loop(10000);
    double ns = std::chrono::duration<double, std::nano>(
                    std::chrono::steady_clock::now() - start)
                    .count() /
                10000;
    std::printf("FRAMEWORK_PAIR sample=%d ns=%.3f\n", i, ns);
  }
  require(manager.stats().active_allocations == 0);
#ifndef INFINIRT_BASELINE
  require(!client.stats().live_bytes && client.stats().peak_bytes == 3 * block);
  bridge->client = nullptr;
#else
  bridge->pool = nullptr;
#endif
#ifdef INFINIRT_MODERN_BRIDGE
  require(!lm_client.stats().live_bytes);
  manager.retire_stream(lm_stream);
  check(r::StreamDestroy(lm_stream));
  std::puts("MODERN_BRIDGE_OK");
#else
  pool.reset();
#endif
  manager.retire_stream(s);
}
}  // namespace
int main() {
  rt::Device d(r::generated_detail::kDefaultDeviceType);
  rt::DeviceGuard guard(d.type(), d.index(), true);
  r::Stream stream{};
  check(r::StreamCreate(&stream));
  run(d, stream);
  check(r::StreamDestroy(stream));
}
