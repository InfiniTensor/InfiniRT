#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/stream_memory_pool.h>

#include <stdexcept>

#include "device_probe.h"

using namespace infini::rt;

int main(int argc, char** argv) {
  const Device device(test::RunHostTests(argc, argv)
                          ? Device::Type::kCpu
                          : runtime::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(device.type())) return status;
  DeviceGuard guard(device.type(), 0, true);
  for (auto policy : {MemoryPoolPolicy::Direct, MemoryPoolPolicy::OnDemand,
                      MemoryPoolPolicy::Arena}) {
    if (device.type() == Device::Type::kKunlun &&
        policy == MemoryPoolPolicy::Arena)
      continue;
    auto owner = [&] {
      StreamMemoryPool pool(device, policy);
      ExecutionContext ctx{device, pool.stream(), 1, &pool};
      auto x = Tensor::empty(device, {{2, 4}, DataType::kFloat32}, &pool);
      auto workspace = ctx.workspace(37);
      if (!ctx.workspace(0).valid() || workspace.capacity() != 37 ||
          x.storage().capacity() != 32)
        throw std::runtime_error("invalid pool storage");
      Resources held;
      held.hold(x, Access::ReadWrite);
      held.hold(workspace);
      CompletionQueue queue(ctx);
      auto done = queue.submit_async(std::move(held), [&] {
        auto* ptr = const_cast<void*>(workspace.data());
        if (runtime::Memset(ptr, 7, workspace.capacity()) != runtime::kSuccess)
          throw std::runtime_error("write workspace");
      });
      done.wait();
      queue.drain();
      return workspace.region(1, 1);
    }();
    unsigned char byte = 0;
    if (runtime::Memcpy(&byte, owner.data(), 1, runtime::kMemcpyDeviceToHost) !=
            runtime::kSuccess ||
        byte != 7)
      throw std::runtime_error("region did not retain its pool");
  }
}
