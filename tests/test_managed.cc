#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/reusable_memory_pool.h>
#include <infinirt.h>

#include <array>
#include <cstring>
#include <stdexcept>
using namespace infini::rt;
namespace r = infini::rt::runtime;
#define CHECK(x)                            \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (false)
template <class F>
void reject(F f) {
  try {
    f();
  } catch (const std::exception&) {
    return;
  }
  throw std::logic_error("expected rejection");
}
int main() {
  CHECK(header_abi == library_abi());
  Device cpu;
  CHECK(capabilities(cpu).device_available && !capabilities(cpu).graph);
  CHECK(!capabilities({Device::Type::kCpu, 1}).device_available);
  auto f = DataType::kFloat32;
  auto b = DataType::kBFloat16;
  auto scalar = Tensor::empty(cpu, {{}, f});
  CHECK(scalar.view().numel() == 1 && scalar.storage().capacity() == 4);
  auto empty = Tensor::empty(cpu, {{0, 4}, f});
  CHECK(!empty.view().numel());
  auto x = Tensor::empty(cpu, {{4, 6}, b});
  auto a = x.slice(1, 1, 2);
  auto c = x.slice(1, 3, 2);
  CHECK(a.byte_offset() == 2 && a.view().stride(0) == 6);
  CHECK(inspect_layout({{4, 2}, b, {6, 1}}).span_bytes == 40);
  CHECK(overlap(a.view(), c.view()) == Overlap::Unknown);
  CHECK(overlap(x.view(), x.view()) == Overlap::Yes);
  CHECK(overlap(scalar.view(), x.view()) == Overlap::No);
  auto p = a.permute({1, 0});
  CHECK(p.view().stride(1) == 6 && p.storage().id() == x.storage().id());
  auto rev = Tensor::bind(x.storage(), 46, {{24}, b, {-1}});
  CHECK(rev.slice(0, 23, 1).byte_offset() == 0);
  auto broadcast = scalar.broadcast_to({4, 6});
  CHECK(broadcast.view().stride(0) == 0);
  reject([&] { broadcast.require(Access::ReadWrite); });
  reject([&] { Tensor::bind(broadcast.storage(), 0, {{1}, f}); });
  reject([&] { a.reshape_view({8}); });
  reject([&] { a.permute({1, 1}); });
  reject([&] { x.slice(1, 2, 4, 2); });
  reject([&] {
    Tensor::bind(x.storage().region(0, 39), 0, {{4, 2}, b, {6, 1}});
  });
  reject([&] { Tensor::bind(x.storage(), 0, {{2}, f, {-1}}); });
  reject([&] { Tensor::bind(x.storage(), 1, {{2}, f}); });
  reject([&] { inspect_layout({{SIZE_MAX, 2}, f}); });
  reject([&] { inspect_layout({{2}, f, {PTRDIFF_MIN}}); });
  reject([&] { inspect_layout({{2}, f, {1}, 42}); });
  reject([&] { inspect_layout({{2}, static_cast<DataType>(-1)}); });
  for (int rank : {8, 9}) {
    auto t = Tensor::empty(cpu, {std::vector<size_t>(rank, 1), f});
    auto& v = t.view();
    for (int i = 0; i < 1000; ++i) CHECK(&v == &t.view());
  }
  int released = 0;
  int data[3] = {2, 4, 6};
  auto make = [&] {
    std::shared_ptr<void> owner(data, [&](void*) { ++released; });
    auto storage =
        Storage::import(cpu, data, sizeof(data), owner, MemoryKind::Host);
    return Tensor::bind(storage, 0, {{3}, DataType::kInt32}).slice(0, 1, 2);
  };
  {
    auto first = make(), second = make();
    CHECK(first.storage().id() != second.storage().id());
    CHECK(*static_cast<const int*>(first.view().data()) == 4 && !released);
  }
  CHECK(released == 2);
  ExecutionContext ctx{cpu, nullptr, 1};
  CompletionQueue q(ctx);
  Resources owners;
  owners.hold(x, Access::ReadOnly);
  owners.hold(ctx.workspace(512));
  q.submit(std::move(owners), [] {});
  q.drain();
  reject([&] { q.submit({}, [] { throw std::runtime_error("partial"); }); });
#ifdef WITH_NVIDIA
  Device gpu{Device::Type::kNvidia, 0};
  DeviceGuard guard(gpu.type(), 0, true);
  auto cap = capabilities(gpu);
  CHECK(cap.graph && cap.events && cap.memory_info);
  infiniDevice_t legacy;
  CHECK(infinirtGetDevice(&legacy, nullptr) == INFINI_STATUS_SUCCESS &&
        legacy == INFINI_DEVICE_NVIDIA);
  ReusableMemoryPool pool(gpu);
  auto s = pool.stream();
  auto current = r::CurrentGraphContext(s);
  CHECK(current.valid());
  auto* block = pool.allocate(128);
  CHECK(pool.can_reuse_queued(block, s, current));
  pool.begin_pin_mode();
  pool.retain_for_capture(block);
  auto lease = pool.commit_pin_mode();
  CHECK(!pool.can_reuse_queued(block, s, current));
  lease.reset();
  pool.deallocate(block);
  int reclaim = 0;
  size_t free, total;
  CHECK(r::MemGetInfo(&free, &total) == r::kSuccess);
  reject([&] { pool.allocate(total + 4096, s, [&] { ++reclaim; }); });
  CHECK(reclaim == 1);
  r::Stream external = nullptr;
  CHECK(r::StreamCreateWithPriority(&external, 0) == r::kSuccess);
  auto* ordered = pool.allocate(1024, external);
  CHECK(r::MemsetAsync(ordered, 42, 1024, external) == r::kSuccess);
  CHECK(r::StreamSynchronize(external) == r::kSuccess);
  pool.deallocate(ordered);
  CHECK(r::StreamDestroy(external) == r::kSuccess);
  ExecutionContext g{gpu, s, 12};
  auto storage = g.workspace(1024, 16);
  auto ptr = const_cast<void*>(storage.data());
  CompletionQueue queue(g, 2, 2048);
  auto token = std::make_shared<int>(1);
  std::weak_ptr<int> weak = token;
  Resources hold;
  hold.hold(token);
  hold.hold(storage);
  token.reset();
  reject([&] {
    queue.submit(std::move(hold), [&] {
      CHECK(r::MemsetAsync(ptr, 1, 1024, s) == r::kSuccess);
      throw std::runtime_error("submitted");
    });
  });
  CHECK(!weak.expired());
  queue.drain();
  CHECK(weak.expired());
  reject([&] {
    CapturedGraph::capture(g, {}, [] { throw std::runtime_error("cancel"); });
  });
  std::array<unsigned char, 1024> result{};
  {
    Resources pinned;
    pinned.hold(storage);
    auto graph = CapturedGraph::capture(g, std::move(pinned), [&] {
      CHECK(r::MemsetAsync(ptr, 47, 1024, s) == r::kSuccess);
    });
    auto stale = g;
    ++stale.generation;
    reject([&] { graph.launch(stale); });
    for (int i = 0; i < 5; ++i) graph.launch(g);
  }
  CHECK(r::Memcpy(result.data(), ptr, 1024, r::kMemcpyDeviceToHost) ==
        r::kSuccess);
  for (auto x : result) CHECK(x == 47);
#endif
}
