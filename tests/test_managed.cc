#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/stream_memory_pool.h>

#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "device_probe.h"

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
namespace {
void CheckMixedBackend(Device gpu, ExecutionContext host,
                       CompletionQueue& cpu) {
  DeviceGuard select(gpu.type(), gpu.index(), true);
  r::Stream stream{};
  CHECK(r::StreamCreate(&stream) == r::kSuccess);
  {
    ExecutionContext consumer{gpu, stream, 1};
    r::Event done{};
    CHECK(r::EventCreate(&done) == r::kSuccess);
#ifdef WITH_NVIDIA
    CHECK(cudaLaunchHostFunc(
              stream,
              [](void*) {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
              },
              nullptr) == cudaSuccess);
#endif
    CHECK(r::EventRecord(done, stream) == r::kSuccess);
    consumer.wait(gpu, done);
    host.wait(gpu, done);
    CHECK(r::EventQuery(done) == r::kSuccess);
    CHECK(runtime_device_type() == gpu.type());
    CHECK(r::EventDestroy(done) == r::kSuccess);
    {
      DeviceGuard source(Device::Type::kCpu, 0, true);
      CHECK(r::EventCreate(&done) == r::kSuccess);
      CHECK(r::EventRecord(done, nullptr) == r::kSuccess);
      consumer.wait(Device{}, done);
      CHECK(runtime_device_type() == Device::Type::kCpu);
      CHECK(r::EventDestroy(done) == r::kSuccess);
    }

    // Owners released inline, on exception or before admission can select
    // another backend. The caller must still see its original selection.
    for (int path = 0; path < 3; ++path) {
      Resources resources;
      bool released = false, called = false;
      resources.hold(std::shared_ptr<void>(nullptr, [&](void*) {
        released = true;
        set_runtime_device_type(Device::Type::kCpu);
      }));
      if (path == 2) resources.hold(Storage::allocate(gpu, 64));
      auto submit = [&] {
        cpu.submit(std::move(resources), [&] {
          called = true;
          if (path == 1) throw std::runtime_error("partial");
        });
      };
      if (path) {
        reject(submit);
      } else {
        submit();
      }
      CHECK(released && called == (path != 2));
      CHECK(runtime_device_type() == gpu.type());
    }

    // Holding one byte of a pinned allocation charges its full size.
    CompletionQueue queue(consumer, 16, 4096);
    std::weak_ptr<void> previous;
    for (int i = 0; i < 2; ++i) {
      void* ptr = nullptr;
      CHECK(r::MallocHost(&ptr, 4096) == r::kSuccess);
      auto owner = std::shared_ptr<void>(ptr, [](void* p) { r::FreeHost(p); });
      if (!i) previous = owner;
      auto pinned =
          Storage::import(Device{}, ptr, 4096, owner, MemoryKind::PinnedHost);
      Resources resources;
      resources.hold(pinned.region(0, 1));
      resources.hold(pinned.region(1, 1));
      queue.submit(std::move(resources), [] {});
    }
    CHECK(previous.expired());
    queue.drain();
    Resources ordinary;
    ordinary.hold(Storage::allocate(Device{}, 32));
    reject([&] { queue.submit(std::move(ordinary), [] {}); });
  }
  CHECK(r::StreamDestroy(stream) == r::kSuccess);
}
}  // namespace

void CheckHost() {
  CHECK(header_abi == library_abi());
  Device cpu;
  CHECK(capabilities(cpu).device_available && !capabilities(cpu).graph);
  CHECK(!capabilities({Device::Type::kCpu, 1}).device_available);
  StreamMemoryPool cpu_pool(cpu);
  cpu_pool.deallocate(cpu_pool.allocate(32));
  auto f = DataType::kFloat32;
  for (auto type :
       {DataType::kComplex32, DataType::kComplex64, DataType::kComplex128}) {
    auto t = Tensor::empty(cpu, {{2, 3}, type});
    CHECK(t.storage().capacity() == 6 * kDataTypeToSize.at(type));
    CHECK(t.slice(1, 1, 1).byte_offset() == kDataTypeToSize.at(type));
  }
  for (auto layout :
       {Layout{{2, 1}, f, {1, 42}}, Layout{{1, 3, 1}, f, {-1, 1, 0}},
        Layout{{0, 3}, f, {17, 5}}}) {
    auto t = Tensor::empty(cpu, layout);
    CHECK(inspect_layout(layout).contiguous && t.view().IsContiguous());
    (void)t.reshape_view({t.view().numel()});
  }
  TensorView malformed{nullptr, {2, 3}, f, cpu, {1}};
  CHECK(!malformed.IsContiguous());
  {
    auto x = Tensor::empty(cpu, {{1, 1}, f});
    auto y = std::move(x);
    reject([&] { x.require(Access::ReadWrite); });
    reject([&] { (void)x.view(); });
    auto broadcast = y.broadcast_to({1, 4});
    CHECK(broadcast.view().HasBroadcastDim());
    reject([&] {
      TensorView invalid{nullptr, {1, 4}, f, cpu, {1}};
      (void)invalid.HasBroadcastDim();
    });
    auto one = Tensor::bind(y.storage(), 0, {{1}, f, {PTRDIFF_MIN}});
    auto slice = one.slice(0, 0, 1);
    CHECK(slice.view().stride(0) == PTRDIFF_MIN);
    auto none = one.slice(0, 0, 0, SIZE_MAX);
    CHECK(none.view().numel() == 0);
    struct BadAllocator : Allocator {
      Storage stash = Storage::allocate(Device{}, 16);
      Storage allocate(Device, std::size_t) override {
        return std::move(stash);
      }
    } bad;
    ExecutionContext context{cpu, nullptr, 1, &bad};
    (void)context.workspace(16);
    reject([&] { (void)context.workspace(16); });
  }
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
  reject(
      [&] { Tensor::bind(x.storage().region(0, 39), 0, {{4, 2}, b, {6, 1}}); });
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
  reject([&] { ctx.wait(cpu, nullptr); });
  Resources owners;
  owners.hold(x, Access::ReadOnly);
  owners.hold(ctx.workspace(512));
  q.submit(std::move(owners), [] {});
  q.drain();
  reject([&] { q.submit({}, [] { throw std::runtime_error("partial"); }); });
}

int main(int argc, char** argv) {
  if (test::RunHostTests(argc, argv)) {
    CheckHost();
    return 0;
  }
  const auto accelerator = r::generated_detail::kDefaultDeviceType;
  if (int status = test::ProbeDevices(accelerator)) return status;
  ExecutionContext ctx{Device{}, nullptr, 1};
  CompletionQueue host(ctx);
  CheckMixedBackend({accelerator, 0}, ctx, host);
#ifdef WITH_NVIDIA
  Device gpu{Device::Type::kNvidia, 0};
  DeviceGuard guard(gpu.type(), 0, true);
  auto cap = capabilities(gpu);
  CHECK(cap.graph && cap.events && cap.memory_info);
  CHECK(runtime_device_type() == gpu.type());
  StreamMemoryPool pool(gpu);
  auto s = pool.stream();
  auto current = r::CurrentGraphContext(s);
  CHECK(current.valid());
  CHECK(cudaSetDevice(-1) == cudaErrorInvalidDevice);
  auto* block = pool.allocate(128);
  (void)cudaGetLastError();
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
  reject([&] { pool.allocate_on_stream(total + 4096, s, [&] { ++reclaim; }); });
  CHECK(reclaim == 1);
  r::Stream external = nullptr;
  CHECK(r::StreamCreateWithPriority(&external, 0) == r::kSuccess);
  auto* ordered = pool.allocate_on_stream(1024, external);
  CHECK(r::MemsetAsync(ordered, 42, 1024, external) == r::kSuccess);
  CHECK(r::StreamSynchronize(external) == r::kSuccess);
  pool.deallocate(ordered);
  CHECK(r::StreamDestroy(external) == r::kSuccess);
  ExecutionContext g{gpu, s, 12};
  {
    CompletionQueue q(g, 1);
    Resources first;
    first.hold(std::shared_ptr<void>(
        nullptr, [](void*) { set_runtime_device_type(Device::Type::kCpu); }));
    q.submit(std::move(first), [] {});
    q.submit({}, [&] { CHECK(runtime_device_type() == gpu.type()); });
    q.poll();
    auto delay = [&] {
      CHECK(cudaLaunchHostFunc(
                s,
                [](void*) {
                  std::this_thread::sleep_for(std::chrono::milliseconds(40));
                },
                nullptr) == cudaSuccess);
    };
    q.submit({}, delay);
    q.drain();
    CHECK(cudaStreamQuery(s) == cudaSuccess);
    reject([&] {
      q.submit({}, [&] {
        delay();
        throw std::runtime_error("partial");
      });
    });
    q.drain();
    CHECK(cudaStreamQuery(s) == cudaSuccess);
    bool ran = false;
    reject([&] {
      CapturedGraph::capture(g, {}, [&] { q.submit({}, [&] { ran = true; }); });
    });
    CHECK(!ran);
    reject([&] {
      CapturedGraph::capture(g, {}, [] {
        set_runtime_device_type(Device::Type::kCpu);
        throw std::runtime_error("cancel");
      });
    });
    cudaStreamCaptureStatus state;
    CHECK(cudaStreamIsCapturing(s, &state) == cudaSuccess);
    CHECK(state == cudaStreamCaptureStatusNone);
  }
  {
    CompletionQueue q(g, 256, 65536);
    std::weak_ptr<void> previous;
    for (int i = 0; i < 2; ++i) {
      auto parent = Storage::allocate(gpu, 65536);
      if (!i) previous = parent.retain();
      Resources batch;
      batch.hold(parent.region(0, 1));
      batch.hold(parent.region(1, 1));
      q.submit(std::move(batch), [] {});
    }
    CHECK(previous.expired());
    q.drain();
  }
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
