// Installed InfiniOps device contract test. Enable runtime/contiguous_cat.
#include <infini/ops/contracts/cat.h>
#include <infini/ops/rt.h>
#include <infini/rt/device_guard.h>
#include <infini/rt/stream_memory_pool.h>

#include <array>
#include <cstdio>
#include <stdexcept>

namespace rt = infini::rt;
namespace ops = infini::ops;
namespace r = infini::rt::runtime;

void check(bool ok) {
  if (!ok) throw std::runtime_error("RT/Ops device bridge invariant");
}

int main() {
  const rt::Device device(r::generated_detail::kDefaultDeviceType, 0);
  rt::DeviceGuard guard(device.type(), device.index(), true);
  r::Stream producer{}, consumer{};
  check(r::StreamCreate(&producer) == r::kSuccess);
  check(r::StreamCreate(&consumer) == r::kSuccess);
  {
    rt::MemoryManager arena(device, {rt::MemoryPoolPolicy::Arena, 16u << 20});
    {
      auto client = arena.bind(consumer);
      auto ctx = ops::make_context(client);
      auto scratch = ctx.acquire_workspace(4096);
      check(scratch.data && client.stats().live_bytes == 4096);
      auto x = rt::Tensor::empty(device, {{4, 3}, rt::DataType::kInt32, {}});
      auto y = client.empty({{3, 1}, rt::DataType::kInt32, {}});
      auto z = rt::Tensor::empty(device, {{3, 4}, rt::DataType::kInt32, {}});
      auto sub = x.narrow(0, 1, 3).transpose(0, 1).read_only();
      check(sub.storage().id() == x.storage().id() && sub.byte_offset() == 12);
      check(arena.stats().active_allocations == 4);
      const ops::Policy policy{std::string("runtime.contiguous.cat:") +
                               ops::contracts::Cat::hash};
      std::array<int, 12> values{}, result{};
      for (int round = 1; round <= 8; ++round) {
        for (int i = 0; i < 12; ++i) values[i] = round * 100 + i;
        check(r::Memcpy(x.mutable_data(), values.data(), sizeof(values),
                        r::kMemcpyHostToDevice) == r::kSuccess);
        // Producer modifies row 1 asynchronously before the Ops reader.
        auto* ptr = static_cast<int*>(x.mutable_data(producer));
        check(r::MemsetAsync(ptr + 3, 0, 3 * sizeof(int), producer) ==
              r::kSuccess);
        check(r::MemsetAsync(y.mutable_data(consumer), 0, y.nbytes(),
                             consumer) == r::kSuccess);
        ops::functional::cat(ctx, {ops::read(ctx, sub), ops::read(ctx, y)},
                             ops::write(ctx, z), {-1}, policy);
        // Reusing the producer must wait for Cat to finish reading.
        check(r::MemsetAsync(x.mutable_data(producer), 0, x.nbytes(),
                             producer) == r::kSuccess);
        auto* p = z.data(producer);
        check(r::StreamSynchronize(producer) == r::kSuccess);
        check(r::Memcpy(result.data(), p, sizeof(result),
                        r::kMemcpyDeviceToHost) == r::kSuccess);
        for (int i = 0; i < 3; ++i) {
          check(result[i * 4] == 0 && result[i * 4 + 1] == values[6 + i] &&
                result[i * 4 + 2] == values[9 + i] && result[i * 4 + 3] == 0);
        }
      }
    }
    {
      rt::StreamMemoryPool pool(device, rt::MemoryPoolPolicy::Arena);
      auto ctx = ops::make_context(arena.bind(pool.stream()));
      rt::Layout layout{{3, 2}, rt::DataType::kInt32, {}};
      auto x = rt::Tensor::empty(device, layout, &pool);
      auto y =
          rt::Tensor::empty(device, {{3, 4}, rt::DataType::kInt32, {}}, &pool);
      auto out = ops::write(ctx, x);
      check(r::MemsetAsync(out.data(), 1, x.nbytes(), pool.stream()) ==
            r::kSuccess);
      const ops::Policy policy{std::string("runtime.contiguous.cat:") +
                               ops::contracts::Cat::hash};
      ops::functional::cat(ctx, {ops::read(ctx, x), ops::read(ctx, x)},
                           ops::write(ctx, y), {-1}, policy);
      check(r::StreamSynchronize(pool.stream()) == r::kSuccess);
      std::array<int, 12> data{};
      check(r::Memcpy(data.data(), y.data(), y.nbytes(),
                      r::kMemcpyDeviceToHost) == r::kSuccess);
      for (int v : data) check(v == 0x01010101);
      std::puts("OPS_SINGLE_STREAM_OK cat=12");
    }
    check(!arena.stats().active_allocations);
    arena.retire_stream(consumer);
  }
  check(r::ReleaseMemoryPool() == r::kSuccess);
  check(r::StreamDestroy(consumer) == r::kSuccess);
  check(r::StreamDestroy(producer) == r::kSuccess);
  std::puts("OPS_DEVICE_OK cat=96 streams=2 rounds=8 live=0");
}
