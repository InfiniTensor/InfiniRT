#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/memory_manager.h>
#include <infini/rt/stream_memory_pool.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "device_probe.h"
#include "test_helper.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
#define CHECK(x)                            \
  do {                                      \
    if (!(x)) throw std::runtime_error(#x); \
  } while (false)
constexpr auto reject = test::ExpectThrows<std::exception>;
static_assert(!std::is_constructible_v<TensorView, Tensor&&>);
static_assert(!std::is_constructible_v<TensorView, Tensor&>);
static_assert(!std::is_convertible_v<const Tensor&, TensorView>);
static_assert(!std::is_convertible_v<const Tensor&&, TensorView>);
template <class T, class = void>
struct CanBorrow : std::false_type {};
template <class T>
struct CanBorrow<T, std::void_t<decltype(std::declval<T>().data())>>
    : std::true_type {};
static_assert(CanBorrow<const Storage&>::value);
static_assert(!CanBorrow<Storage&&>::value &&
              !CanBorrow<const Storage&&>::value);
static_assert(!CanBorrow<Tensor&&>::value && !CanBorrow<const Tensor&&>::value);
static_assert(std::is_copy_assignable_v<Tensor>);
static_assert(std::is_nothrow_move_assignable_v<Tensor>);
constexpr auto f32 = DataType::kFloat32;
void layouts(Device d, MemoryClient& maker, r::Stream s) {
  auto x = maker.empty({{4, 6}, f32, {}});
  auto alias = x;
  auto old = alias.storage().id();
  alias = alias.transpose(0, 1);
  CHECK(alias.shape()[0] == 6 && x.shape()[0] == 4 &&
        alias.storage().id() == old && alias.data() == x.data());
  alias = x;
  auto high_alias = x.reshape_view({1, 1, 1, 1, 1, 1, 1, 4, 6});
  alias = high_alias;
  CHECK(alias.ndim() == 9 && alias.data() == x.data());
  alias = x.read_only();
  reject([&] { alias.mutable_data(); });
  alias = maker.empty({{7}, DataType::kUInt8, {}});
  CHECK(alias.dtype() == DataType::kUInt8 && alias.storage().id() != old);
  alias = x;
  CHECK(inspect_view(alias.view()).elements == 24);
  auto* p = x.mutable_data();
  reject([&] { inspect_view(TensorView(p, {2, 3}, f32, d, {1})); });
  reject([&] { inspect_view(TensorView(nullptr, {1}, f32, d)); });
  reject([&] {
    inspect_view(
        TensorView(p, {std::numeric_limits<size_t>::max() / 2 + 1, 2}, f32, d));
  });
  CHECK(!inspect_view(TensorView(nullptr, {0}, f32, d)).elements);
  const auto& desc = x.view();
  CHECK(desc.size_at(-2) == 4 && desc.stride_at(-1) == 1);
  reject([&] { (void)desc[4]; });
  reject([&] { (void)desc[-5]; });
  reject([&] { (void)desc.stride_at(2); });
  reject(
      [&] { (void)desc.size_at(std::numeric_limits<std::ptrdiff_t>::min()); });
  auto rank3 = x.unsqueeze(0);
  reject([&] { (void)rank3.view().T(); });
  TensorView scalar_desc(nullptr, {}, f32, d);
  TensorView empty_desc(nullptr, {0, 3}, f32, d);
  CHECK(empty_desc.ToString().find("shape=[0, 3]") != std::string::npos);
  CHECK(scalar_desc.ToString().find("shape=[]") != std::string::npos);
  reject([&] { (void)scalar_desc[0]; });
  reject([&] { (void)scalar_desc.T(); });
  reject([&] { (void)empty_desc[0]; });
  auto before = maker.stats();
  auto permuted = x.transpose(0, 1);
  CHECK(permuted.data() == x.data() && permuted.strides()[0] == 1 &&
        permuted.strides()[1] == 6 &&
        maker.stats().live_allocations == before.live_allocations);
  CHECK(desc.ToString().find("strides=[6, 1]") != std::string::npos);
  auto v = x.narrow(1, 1, 4).transpose(1, 0);
  CHECK(v.data() == static_cast<const float*>(x.data()) + 1);
  CHECK(v.storage().id() == x.storage().id() && v.byte_offset() == 4);
  CHECK(v.nbytes() == 64 && v.span_bytes() == 88 &&
        v.storage().capacity() == 96);
  CHECK(!v.is_contiguous() && v.strides()[0] == 1 && v.strides()[1] == 6);
  auto y = v.unsqueeze(2).unsqueeze(0).squeeze(0).squeeze(2);
  CHECK(y.shape() == v.shape() && y.strides() == v.strides() &&
        y.data() == v.data());
  auto ro = y.read_only();
  reject([&] { ro.mutable_data(); });
  reject([&] { ro.mutable_data(s); });
  auto read_storage = ro.storage();
  reject([&] { read_storage.mutable_data(); });
  reject([&] { ro.copy_from(v, s); });
  reject([&] { v.squeeze(0); });
  reject([&] { v.unsqueeze(3); });
  reject([&] { v.transpose(0, 2); });
  reject([&] { v.reshape_view({16}); });
  reject([&] { v.copy_from(v.transpose(0, 1), s); });
  auto flat = x.slice(1, 0, 3, 2).reshape_view({12});
  CHECK(flat.strides()[0] == 2 && flat.data() == x.data());
  auto split = flat.reshape_view({2, 1, 3, 2});
  CHECK(split.strides()[0] == 12 && split.strides()[2] == 4);
  auto rev =
      Tensor::bind(x.storage(), 92, {{4, 6}, f32, {-6, -1}}).reshape_view({24});
  auto last = rev.slice(0, 23, 1);
  CHECK(rev.strides()[0] == -1 && last.data() == x.data());
  auto broad = x.narrow(0, 0, 1).broadcast_to({4, 6});
  CHECK(broad.span_bytes() == 24 && broad.nbytes() == 96);
  reject([&] { broad.reshape_view({24}); });
  reject([&] { broad.mutable_data(); });
  auto empty = x.narrow(0, 4, 0).reshape_view({0, 5});
  CHECK(!empty.numel() && !empty.span_bytes());
  // A zero cuts off products to its left, never an overflowing suffix.
  const auto max_dim = std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
  auto zero = empty.reshape_view({max_dim, 2, 0, 5});
  CHECK(zero.strides() == (TensorView::Strides{0, 0, 5, 1}));
  try {
    (void)empty.reshape_view({0, 2, max_dim});
    CHECK(false);
  } catch (const std::length_error&) {
  }
  for (std::size_t rank : {8, 9}) {
    std::vector<std::size_t> dims(rank, 1);
    dims.front() = 4;
    dims.back() = 6;
    auto derived = rev.read_only().reshape_view(dims);
    dims.back() = 0;
    CHECK(derived.ndim() == rank && derived.shape().back() == 6);
    CHECK(derived.storage().id() == x.storage().id() &&
          derived.byte_offset() == 92 && derived.data() == rev.data());
    CHECK(derived.strides().front() == -6 && derived.strides().back() == -1);
    reject([&] { derived.mutable_data(); });
  }
  auto scalar = Tensor::bind(x.storage(), 0, {{}, f32, {}});
  CHECK(scalar.unsqueeze(0).squeeze(0).ndim() == 0);
  auto high =
      scalar.reshape_view(std::vector<std::size_t>(12, 1)).transpose(1, 11);
  CHECK(high.ndim() == 12 && high.data() == scalar.data());
  auto same = x.contiguous();
  CHECK(same.storage().id() == x.storage().id());
  auto sameDevice = x.to(d);
  CHECK(sameDevice.storage().id() == x.storage().id());
  if (d.type() != Device::Type::kCpu) reject([&] { v.clone(&maker); });
  std::array<float, 24> data{};
  for (int i = 0; i < 24; ++i) data[i] = float(i);
  CHECK(r::Memcpy(x.mutable_data(), data.data(), 96, r::kMemcpyHostToDevice) ==
        r::kSuccess);
  auto dense = v.contiguous(&maker, s);
  CHECK(dense.is_contiguous() && dense.storage().id() != x.storage().id());
  std::array<float, 16> result{};
  CHECK(r::Memcpy(result.data(), dense.data(), 64, r::kMemcpyDeviceToHost) ==
        r::kSuccess);
  for (int i = 0; i < 16; i++) CHECK(result[i] == 1 + i / 4 + 6 * (i % 4));
  // Copy pairs across two groups, reversing the middle axis and preserving
  // the gaps in the destination. A broadcast input repeats each group's pair.
  auto pairs = Tensor::bind(x.storage(), 4 * sizeof(float),
                            {{2, 3, 2}, f32, {12, -2, 1}});
  auto padded = maker.empty({{2, 3, 4}, f32, {}});
  auto middle = padded.narrow(2, 1, 2);
  CHECK(r::Memcpy(padded.mutable_data(), data.data(), padded.nbytes(),
                  r::kMemcpyHostToDevice) == r::kSuccess);
  for (bool repeat : {false, true}) {
    auto input = repeat ? pairs.narrow(1, 0, 1).broadcast_to({2, 3, 2}) : pairs;
    middle.copy_from(input, s);
    CHECK(r::Memcpy(data.data(), padded.data(), padded.nbytes(),
                    r::kMemcpyDeviceToHost) == r::kSuccess);
    for (int i = 0; i < 6; ++i) {
      int first = 12 * (i / 3) + 4 - (repeat ? 0 : 2 * (i % 3));
      CHECK(data[4 * i] == 4 * i && data[4 * i + 3] == 4 * i + 3);
      CHECK(data[4 * i + 1] == first && data[4 * i + 2] == first + 1);
    }
  }
  // The longest axis is outside the heads. Preserve padding on both sides.
  auto kv = x.reshape_view({2, 6, 2}).transpose(0, 1);
  auto cache = maker.empty({{6, 2, 4}, f32, {}});
  std::array<float, 48> cells{};
  CHECK(r::Memcpy(cache.mutable_data(), cells.data(), cache.nbytes(),
                  r::kMemcpyHostToDevice) == r::kSuccess);
  cache.narrow(2, 1, 2).copy_from(kv, s);
  CHECK(r::Memcpy(cells.data(), cache.data(), cache.nbytes(),
                  r::kMemcpyDeviceToHost) == r::kSuccess);
  for (int i = 0; i < 12; ++i) {
    int first = 12 * (i % 2) + 2 * (i / 2);
    CHECK(cells[4 * i] == 0 && cells[4 * i + 3] == 0);
    CHECK(cells[4 * i + 1] == first && cells[4 * i + 2] == first + 1);
  }
  // Many short rows with a nonzero origin. Copy raw bits,
  // including NaN payloads, without changing the adjacent columns.
  auto rows = maker.empty({{32, 96}, DataType::kBFloat16, {}});
  std::array<std::uint16_t, 32 * 96> bits{}, copied{};
  for (std::size_t i = 0; i < bits.size(); ++i) bits[i] = 0x7f00 + i;
  CHECK(r::Memcpy(rows.mutable_data(), bits.data(), rows.nbytes(),
                  r::kMemcpyHostToDevice) == r::kSuccess);
  auto blocks =
      maker.empty({{2, 17, 32}, DataType::kBFloat16, {}}).narrow(1, 1, 16);
  blocks.copy_from(rows.narrow(1, 32, 32).reshape_view({2, 16, 32}), s);
  auto packed = blocks.contiguous(&maker, s).reshape_view({32, 32});
  rows.narrow(1, 64, 32).copy_from(packed, s);
  CHECK(r::Memcpy(copied.data(), rows.data(), rows.nbytes(),
                  r::kMemcpyDeviceToHost) == r::kSuccess);
  for (std::size_t i = 0; i < bits.size(); ++i)
    CHECK(copied[i] == bits[i % 96 >= 64 ? i - 32 : i]);

  auto reverse = rev.clone(&maker, s);
  CHECK(r::Memcpy(data.data(), reverse.data(), 96, r::kMemcpyDeviceToHost) ==
        r::kSuccess);
  for (int i = 0; i < 24; i++) CHECK(data[i] == 23 - i);
#ifdef WITH_CPU
  if (d.type() != Device::Type::kCpu) {
    auto host = dense.to(Device(Device::Type::kCpu), nullptr, s);
    auto back = host.to(d, &maker, s);
    CHECK(back.data() != dense.data());
    CHECK(r::Memcpy(data.data(), back.data(), 64, r::kMemcpyDeviceToHost) ==
          r::kSuccess);
    for (int i = 0; i < 16; i++) CHECK(data[i] == result[i]);
  }
#endif
}
void graph_lifetime(Device d, MemoryClient& maker, r::Stream s) {
#ifdef INFINI_RT_HAS_GRAPH_API
  if (!s || !capabilities(d).graph) return;
  ExecutionContext ctx{d, s, 1, &maker};
  CompletionQueue queue(ctx);
  auto out = Tensor::empty(d, {{128}, DataType::kUInt8, {}}, &maker);
  std::weak_ptr<void> token;
  auto graph = [&] {
    auto input = Tensor::empty(d, {{256}, DataType::kUInt8, {}}, &maker);
    auto part = input.narrow(0, 64, 128).read_only();
    token = part.storage().retain();
    CHECK(r::MemsetAsync(input.mutable_data(), 73, 256, s) == r::kSuccess);
    CHECK(r::StreamSynchronize(s) == r::kSuccess);
    Resources held;
    held.hold(part, Access::ReadOnly);
    held.hold(out, Access::ReadWrite);
    return CapturedGraph::capture(ctx, std::move(held), [&] {
      CHECK(r::MemcpyAsync(out.mutable_data(), part.data(), 128,
                           r::kMemcpyDeviceToDevice, s) == r::kSuccess);
    });
  }();
  CHECK(!token.expired());
  for (int i = 0; i < 8; ++i) graph.launch(ctx);
  auto done = graph.release_async(queue);
  CHECK(done.wait_for(std::chrono::seconds(10)));
  queue.drain();
  CHECK(token.expired());
  std::array<unsigned char, 128> result{};
  CHECK(r::Memcpy(result.data(), out.data(), 128, r::kMemcpyDeviceToHost) ==
        r::kSuccess);
  for (auto x : result) CHECK(x == 73);
  std::puts("TENSOR_GRAPH replay=8 released=1");
#else
  (void)d;
  (void)maker;
  (void)s;
#endif
}
void sharing(Device d, MultiStreamMemoryPool& pool, MemoryClient& maker,
             r::Stream a, r::Stream b, r::Stream c) {
  constexpr size_t bytes = 4096, rounds = 32;
  auto x = Tensor::empty(d, {{bytes + 64}, DataType::kUInt8, {}}, &maker);
  auto sub = x.storage().region(16, bytes + 16).region(16, bytes);
  auto src = Tensor::bind(sub, 0, {{bytes}, DataType::kUInt8, {}}).read_only();
  auto empty = maker.allocate(d, 0);
  pool.record_use(empty, b);
  pool.acquire(empty, a);
  MultiStreamMemoryPool foreign(d, {MemoryPoolPolicy::OnDemand});
  reject([&] { foreign.record_use(sub, b); });
  reject([&] { foreign.acquire(empty, a); });
  reject([&] { pool.acquire(src.storage(), a); });
  auto fake = Storage::import(d, x.mutable_data(), x.nbytes() + 1,
                              x.storage().retain(), sub.kind());
  reject([&] { pool.record_use(fake, b); });
  reject([&] { fake.record_stream(b); });
  auto lhs = pool.allocate_shared(rounds * bytes, b);
  auto rhs = pool.allocate_shared(rounds * bytes, c);
  for (size_t i = 0; i < rounds; i++) {
    if (d.type() == Device::Type::kCpu)
      std::memset(x.mutable_data(), i + 1, x.nbytes());
    else
      CHECK(r::MemsetAsync(x.mutable_data(), i + 1, x.nbytes(), a) ==
            r::kSuccess);
    CHECK(src.data(b) == src.data());
    CHECK(src.data(c) == src.data());
    auto copy = [&](std::byte* out, r::Stream stream) {
      if (d.type() == Device::Type::kCpu)
        std::memcpy(out, src.data(), bytes);
      else
        CHECK(r::MemcpyAsync(out, src.data(), bytes, r::kMemcpyDeviceToDevice,
                             stream) == r::kSuccess);
    };
    copy(lhs.get() + i * bytes, b);
    copy(rhs.get() + i * bytes, c);
    CHECK(x.mutable_data(a) == x.data());
  }
  if (a) CHECK(r::StreamSynchronize(a) == r::kSuccess);
  std::vector<unsigned char> result(rounds * bytes);
  for (auto p : {lhs, rhs}) {
    CHECK(r::Memcpy(result.data(), p.get(), result.size(),
                    r::kMemcpyDeviceToHost) == r::kSuccess);
    for (size_t i = 0; i < result.size(); ++i)
      CHECK(result[i] == 1 + i / bytes);
  }
  std::printf("TENSOR verified=%zu readers=2 rounds=%zu\n", 2 * result.size(),
              rounds);
}
void managed_copies(Device d, MemoryManager& memory, r::Stream a, r::Stream b) {
  auto src = memory.bind("input", a), dst = memory.bind("output", b);
  auto client = src;
  auto session = ExecutionContext::on(client);
  client = dst;
  auto retained = session;
  CHECK(retained.borrow().generation == session.borrow().generation);
  {
    auto scratch = retained.workspace(64);
    auto moved = std::move(scratch);
    CHECK(!scratch.valid() && !scratch.data() && moved.valid());
    CHECK(src.stats().live_bytes == 64 && dst.stats().live_bytes == 0);
  }
  const Layout l{{64, 64}, DataType::kUInt8, {}};
  auto x = session.empty(l);
  auto y = dst.empty(l);
  auto region = x.storage().region(64, 128);
  auto narrow = Tensor::bind(region, 64, {{64}, DataType::kUInt8, {}});
  CHECK(narrow.byte_offset() == 64 && narrow.byte_offset(x.storage()) == 128);
  reject([&] { narrow.byte_offset(y.storage()); });
  reject([&] { x.storage().offset_from(region); });
  reject([&] {
    overlap(TensorView(x.mutable_data(), {64, 64}, DataType::kUInt8, d, {}),
            x.view());
  });
  for (int i = 1; i <= 8; ++i) {
    if (a) {
      CHECK(r::MemsetAsync(x.mutable_data(a), i, x.nbytes(), a) == r::kSuccess);
      CHECK(r::MemsetAsync(y.mutable_data(a), 0, y.nbytes(), a) == r::kSuccess);
    } else
      std::memset(x.mutable_data(), i, x.nbytes());
    if (i % 2)
      y.copy_from(x, b);
    else
      y.copy_from(x, dst);
    std::array<unsigned char, 4096> out{};
    CHECK(r::Memcpy(out.data(), y.data(), out.size(), r::kMemcpyDeviceToHost) ==
          r::kSuccess);
    for (auto v : out) CHECK(v == i);
  }
  auto copy = x.clone(dst);
  auto same = copy.contiguous(src);
  CHECK(copy.data() != x.data() && same.storage().id() == copy.storage().id());
  auto t = x.narrow(0, 0, 2).narrow(1, 0, 2).transpose(0, 1).contiguous(dst);
  CHECK(t.is_contiguous() && t.storage().id() != x.storage().id());
  auto alias = x.to(d, dst);
  CHECK(alias.storage().id() == x.storage().id());
  // An arbitrary external owner still permits preordered blocking copies.
  auto owner = std::make_shared<Tensor>(x);
  auto imported = Storage::import(d, x.mutable_data(), x.nbytes(), owner,
                                  a ? MemoryKind::Device : MemoryKind::Host);
  y.copy_from(Tensor::bind(imported, 0, l), b);
  if (a) reject([&] { imported.record_stream(b); });
}
void single_stream(Device d, r::Stream foreign, MemoryPoolPolicy policy) {
  StreamMemoryPool pool(d, policy);
  auto stream = pool.stream();
  auto t = Tensor::empty(d, {{32}, DataType::kUInt8, {}}, &pool);
  auto slice = t.narrow(0, 4, 8);
  CHECK(slice.mutable_data(stream) == slice.data());
  CHECK(slice.data(stream) == slice.data());
  if (foreign) {
    reject([&] { t.mutable_data(foreign); });
    reject([&] { slice.data(foreign); });
    auto fake = Storage::import(d, t.mutable_data(), 33, t.storage().retain(),
                                MemoryKind::Device);
    reject([&] { fake.record_stream(stream); });
  }
}
void simple_api(Device d, r::Stream a, r::Stream b, MemoryPoolPolicy policy) {
  MemoryPoolOptions opts{policy};
  if (policy == MemoryPoolPolicy::Arena) opts.capacity_bytes = 1 << 20;
  MemoryManager memory(d, opts);
  CHECK(memory.policy() == policy && memory.supports_stream_handoff());
  managed_copies(d, memory, a, b);
  single_stream(d, a, policy);
  auto maker = memory.bind(a);
  auto reader = memory.bind(b);
  auto producer = ExecutionContext::on(d, a, &maker);
  auto consumer = ExecutionContext::on(d, b, &reader);
  CHECK(producer.generation != consumer.generation);
  reject([&] { consumer.wait(Completion{}); });
  if (a != b) reject([&] { (void)ExecutionContext::on(d, a, &reader); });
  {
    auto x = maker.empty({{8, 32}, DataType::kUInt8, {}});
    auto y = reader.allocate(128);
    auto sub = x.narrow(0, 2, 4).read_only();
    CompletionQueue q(producer);
    Resources held;
    held.hold(x, Access::ReadWrite);
    held.hold(sub, Access::ReadOnly);
    CHECK(held.retained_bytes() == 256);
    auto done = q.submit_async(std::move(held), [&] {
      if (a)
        CHECK(r::MemsetAsync(x.mutable_data(), 91, 256, a) == r::kSuccess);
      else
        std::memset(x.mutable_data(), 91, 256);
    });
    if (a)
      CHECK(q.stats().pending_batches == 1 && q.stats().retained_bytes == 256);
    consumer.wait(done);
    auto* out = y.mutable_data();
    if (b)
      CHECK(r::MemcpyAsync(out, sub.data(b), 128, r::kMemcpyDeviceToDevice,
                           b) == r::kSuccess);
    else
      std::memcpy(out, sub.data(b), 128);
    if (a)
      CHECK(r::MemsetAsync(x.mutable_data(a), 42, 256, a) == r::kSuccess);
    else
      std::memset(x.mutable_data(a), 42, 256);
    q.drain();
    CHECK(!q.stats().pending_batches && !q.stats().retained_bytes);
    consumer.wait(done);
    if (a) CHECK(r::StreamSynchronize(a) == r::kSuccess);
    std::array<unsigned char, 128> bytes{};
    CHECK(r::Memcpy(bytes.data(), out, 128, r::kMemcpyDeviceToHost) ==
          r::kSuccess);
    for (auto v : bytes) CHECK(v == 91);
  }
  CHECK(!memory.stats().active_allocations);
  if (a) memory.retire_stream(a);
  if (b) memory.retire_stream(b);
}
// Same handoff syntax as client.empty, including a reader through a
// restricted subregion. Neither the input nor its streams are synchronized
// between producer, the two readers, and the next writer.
void unbound(Device d, r::Stream a, r::Stream b, r::Stream c) {
  constexpr size_t n = 4096;
  auto x = Tensor::empty(d, {{n + 32}, DataType::kUInt8, {}});
  auto view = Tensor::bind(x.storage().region(32, n), 0,
                           {{n}, DataType::kUInt8, {}}, Access::ReadOnly);
  auto y = Tensor::empty(d, {{2 * n}, DataType::kUInt8, {}});
  reject([&] { view.mutable_data(a); });
  if (a) {
    reject([&] { x.mutable_data(nullptr); });
    auto oversized = Storage::import(d, x.mutable_data(), x.nbytes() + 1,
                                     x.storage().retain(), MemoryKind::Device);
    reject([&] { oversized.record_stream(a); });
  }
  for (int i = 1; i <= 4; ++i) {
    if (a) {
      CHECK(r::MemsetAsync(x.mutable_data(a), i, x.nbytes(), a) == r::kSuccess);
      for (int j = 0; j < 2; ++j) {
        auto s = j ? c : b;
        auto* dst = static_cast<std::byte*>(y.mutable_data()) + j * n;
        CHECK(r::MemcpyAsync(dst, view.data(s), n, r::kMemcpyDeviceToDevice,
                             s) == r::kSuccess);
        CHECK(view.data(s) == view.data());
      }
      CHECK(r::MemsetAsync(x.mutable_data(a), 0, x.nbytes(), a) == r::kSuccess);
      CHECK(r::StreamSynchronize(a) == r::kSuccess);
    } else {
      std::memset(x.mutable_data(a), i, x.nbytes());
      std::memcpy(y.mutable_data(), view.data(b), n);
      std::memcpy(static_cast<std::byte*>(y.mutable_data()) + n, view.data(c),
                  n);
    }
    std::array<unsigned char, 2 * n> bytes{};
    CHECK(r::Memcpy(bytes.data(), y.data(), bytes.size(),
                    r::kMemcpyDeviceToHost) == r::kSuccess);
    for (auto value : bytes) CHECK(value == i);
  }
  std::puts("DEFAULT_STREAM_API readers=2 verified=32768");
}
}  // namespace
int run(int argc, char** argv) {
  Device d(test::RunHostTests(argc, argv)
               ? Device::Type::kCpu
               : r::generated_detail::kDefaultDeviceType);
  if (int rc = test::ProbeDevices(d.type())) return rc;
  DeviceGuard guard(d.type(), d.index(), true);
  r::Stream streams[3]{};
  if (d.type() != Device::Type::kCpu)
    for (auto& s : streams) CHECK(r::StreamCreate(&s) == r::kSuccess);
  if (argc < 2 || std::strcmp(argv[1], "--default-only") != 0) {
    {
      MemoryManager manager(d, {MemoryPoolPolicy::Arena, 1 << 20});
      MultiStreamMemoryPool pool(d);
      auto client = manager.bind("test", streams[0]);
      layouts(d, client, streams[0]);
      graph_lifetime(d, client, streams[0]);
      sharing(d, pool, client, streams[0], streams[1], streams[2]);
      CHECK(!client.stats().live_bytes && !manager.stats().active_allocations);
      for (auto s : streams)
        if (s) manager.retire_stream(s);
      manager.trim();
      CHECK(manager.stats().largest_free == (1 << 20));
    }
    for (auto policy : {MemoryPoolPolicy::Arena, MemoryPoolPolicy::Direct,
                        MemoryPoolPolicy::OnDemand})
      simple_api(d, streams[0], streams[1], policy);
    std::puts("STREAM_API policies=3 lifecycle=verified");
  }
  unbound(d, streams[0], streams[1], streams[2]);
  CHECK(r::ReleaseMemoryPool() == r::kSuccess);
  CHECK(execution_diagnostics().last_issue == CleanupIssue::None);
  for (auto s : streams)
    if (s) CHECK(r::StreamDestroy(s) == r::kSuccess);
  return 0;
}
int main(int argc, char** argv) {
  if (argc != 3 || std::strcmp(argv[1], "--soak") != 0) return run(argc, argv);
  const int rounds = std::stoi(argv[2]);
  if (rounds < 1) return 2;
  for (int i = 0; i < rounds; ++i) {
    if (int status = run(1, argv)) return status;
    std::printf("SOAK completed=%d\n", i + 1);
  }
}
