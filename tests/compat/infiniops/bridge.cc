// Standalone CPU contract test. The runtime library never depends on Ops.
#include <infini/ops/contracts/add.h>
#include <infini/rt/memory_manager.h>

#include <iostream>
#include <stdexcept>

namespace rt = infini::rt;
namespace ops = infini::ops;

static void check(bool ok) {
  if (!ok) throw std::runtime_error("InfiniOps bridge invariant failed");
}

static ops::Context make_context(rt::MemoryClient client) {
  ops::Context ctx(client.device());
  ctx.stream = client.allocation_stream();
  ctx.acquire_workspace = [client](std::size_t bytes) mutable {
    auto storage = client.allocate(bytes);
    return ops::WorkspaceLease{
        std::shared_ptr<void>(storage.retain(), storage.mutable_data()), bytes};
  };
  return ctx;
}

int main() {
  const rt::Device cpu{};
  rt::MemoryManager memory(cpu, {rt::MemoryPoolPolicy::Arena, 1 << 20});
  auto producer = memory.bind("producer", nullptr);
  auto client = memory.bind("ops", nullptr);
  auto ctx = make_context(client);
  {
    auto x = producer.empty({{3, 3}, rt::DataType::kFloat32, {}});
    auto* values = static_cast<float*>(x.mutable_data());
    for (int i = 0; i < 9; ++i) values[i] = static_cast<float>(i);
    auto y = x.narrow(0, 1, 2).transpose(0, 1).read_only();
    check(y.storage().id() == x.storage().id() && y.data() == values + 3);
    check(producer.stats().live_allocations == 1 && !y.is_contiguous());

    auto bias = client.empty({{1}, rt::DataType::kFloat32, {}});
    *static_cast<float*>(bias.mutable_data()) = 10;
    auto out = client.empty({{3, 2}, rt::DataType::kFloat32, {}});
    auto* dst = static_cast<float*>(out.mutable_data());
    const ops::Tensor& a = y.view();
    const ops::Tensor& b = bias.view();
    const ops::Tensor& c = out.view();
    ops::functional::add(ctx, a, b, c);
    const float expected[] = {13, 16, 14, 17, 15, 18};
    for (std::size_t i = 0; i < out.numel(); ++i) check(dst[i] == expected[i]);
    check(producer.stats().live_allocations == 1);

    const auto live = client.stats().live_bytes;
    {
      auto scratch = ctx.acquire_workspace(4096);
      check(scratch.data && scratch.size_in_bytes == 4096);
      check(client.stats().live_bytes == live + 4096);
    }
    check(client.stats().live_bytes == live);
  }
  check(memory.stats().active_allocations == 0);
  std::cout
      << "OPS_BRIDGE_OK add=6 offset=12 strides=1,3 workspace=4096 live=0\n";
}
