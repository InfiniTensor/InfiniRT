#include <infini/rt/device_guard.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <stdexcept>

#include "device_probe.h"

using namespace infini::rt;

int main() {
  Device d(runtime::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(d.type())) return status;
  DeviceGuard guard(d.type(), 0, true);
  MultiStreamMemoryPool peer(d);
  auto before = peer.stats();
  std::shared_ptr<ReusableMemoryPool::PinLease> lease;
  {
    ReusableMemoryPool pool(d);
    auto allocate = &ReusableMemoryPool::allocate;
    auto* ptr = (pool.*allocate)(64);
    pool.begin_pin_mode();
    if (!pool.retain_for_capture(ptr)) throw std::runtime_error("pin");
    lease = pool.commit_pin_mode();
    pool.deallocate(ptr);
    if (!lease || pool.pinned_bytes() < 64) throw std::runtime_error("lease");
    if (before.capacity_bytes &&
        peer.stats().active_allocations != before.active_allocations + 1)
      throw std::runtime_error("separate arenas");
  }
  lease.reset();
  if (peer.stats().active_allocations != before.active_allocations)
    throw std::runtime_error("lease retained allocation");
}
