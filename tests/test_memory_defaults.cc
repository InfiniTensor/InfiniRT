#include <infini/rt/device_guard.h>
#include <infini/rt/stream_memory_pool.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

#include "../src/allocation_audit.h"
#include "../src/memory_policy.h"
#include "device_probe.h"

#ifdef __linux__
namespace infini::rt::runtime {
// Inject a failed capacity query before any SDK allocation. The next call
// uses the real query and must not inherit a failed reservation.
static int info_error;
Error MemGetInfo(std::size_t* free, std::size_t* total) {
  if (info_error) return static_cast<Error>(info_error);
  return generated_detail::DefaultErrorRuntime::MemGetInfo(free, total);
}
}  // namespace infini::rt::runtime
#endif

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
using Policy = MemoryPoolPolicy;

#define CHECK(expr)                               \
  do {                                            \
    if (!(expr)) throw std::runtime_error(#expr); \
  } while (false)

void contracts() {
  const auto automatic = MemoryPoolOptions{}.free_percent;
  CHECK(detail::ArenaTarget(1000, 1000, automatic) == 900);
  CHECK(detail::ArenaTarget(970, 1000, automatic) == 900);
  CHECK(detail::ArenaTarget(800, 1000, automatic) == 760);
  CHECK(detail::ArenaTarget(800, 1000, 80) == 640);
  CHECK(detail::ArenaTarget(SIZE_MAX, SIZE_MAX, 100) == SIZE_MAX);
  CHECK(detail::ArenaTarget(SIZE_MAX, SIZE_MAX, automatic) ==
        SIZE_MAX / 10 * 9 + SIZE_MAX % 10 * 9 / 10);
  try {
    detail::ArenaTarget(1000, 1000, 101);
    CHECK(false);
  } catch (const std::invalid_argument&) {
  }
  detail::ActiveRanges live;
  CHECK(!live.insert(1024, 256).second);
  CHECK(!live.insert(1280, 256).second);
  CHECK(live.insert(1000, 25).first == 1024);
  CHECK(live.insert(1024, 1).first == 1024);
  CHECK(live.insert(1281, 1).first == 1280);
  CHECK(live.erase(1024) == 256);
  CHECK(!live.insert(1024, 256).second);
  CHECK(!live.insert(UINTPTR_MAX - 15, 16).second);
  CHECK(live.insert(UINTPTR_MAX, 1).second == 16);
  MemoryPoolOptions options;
  r::MemoryCapabilities caps{true, false, true, true,
                             static_cast<r::Error>(42)};
  auto resolve = [&](bool explicit_policy = false) {
    return detail::ResolveMemoryOptions(options, explicit_policy, caps).policy;
  };
  auto unavailable = [&](const char* reason) {
    CHECK(resolve() == Policy::Direct);
    try {
      resolve(true);
      CHECK(false);
    } catch (const detail::NativeError& e) {
      CHECK(e.status == caps.unsupported);
      CHECK(std::string(e.what()).find(reason) != std::string::npos);
    }
  };
  CHECK(resolve() == Policy::Arena);
  caps.device_identity = false;
  unavailable("identity");
  caps.current_context = true;
  CHECK(resolve() == Policy::Arena);
  caps.memory_info = false;
  unavailable("MemGetInfo");
  options.capacity_bytes = 4096;
  CHECK(resolve(true) == Policy::Arena);
  options.reserve_bytes = 1;
  unavailable("MemGetInfo");
  options.reserve_bytes = 0;
  caps.device_synchronize = false;
  unavailable("DeviceSynchronize");
  options.policy = Policy::OnDemand;
  unavailable("DeviceSynchronize");
  caps.device_synchronize = true;
  CHECK(resolve(true) == Policy::OnDemand);
  caps = {};
  options.policy = Policy::Direct;
  CHECK(resolve(true) == Policy::Direct);
}

void lifecycle(Device d) {
  DeviceGuard guard(d.type(), d.index(), true);
  const auto& caps = r::MemorySupport(d.type());
  const bool host = d.type() == Device::Type::kCpu;
  const bool pooled = !host && caps.has_identity() && caps.memory_info &&
                      caps.device_synchronize;
  CHECK(caps.device_synchronize == r::IsDeviceSynchronizeSupported());
  void* p = nullptr;
  CHECK(r::Malloc(nullptr, 1) == static_cast<r::Error>(1));
#ifdef __linux__
  if (pooled) {
    for (int error : {2, 42}) {
      r::info_error = error;
      CHECK(r::Malloc(&p, 512) == static_cast<r::Error>(error) && !p);
    }
    r::info_error = 0;
  }
#endif
  CHECK(r::Malloc(&p, 512) == r::kSuccess && p);
  {
    StreamMemoryPool legacy(d);
    auto* block = legacy.allocate(256);
    auto storage = Storage::allocate(d, 256);
    CHECK(block && storage.data());
    MultiStreamMemoryPool peer(d);
    auto stats = peer.stats();
    if (pooled) {
      CHECK(stats.active_allocations == 3 && stats.requested_bytes == 1024);
      MemoryPoolOptions previous;
      previous.free_percent = 80;
      MultiStreamMemoryPool joined(d, previous);
      CHECK(joined.stats().active_allocations == 3 &&
            joined.stats().device_reserved_bytes ==
                stats.device_reserved_bytes);
    } else if (!host) {
      CHECK(!stats.capacity_bytes && !stats.device_reserved_bytes);
    }
    legacy.deallocate(block);
  }
  CHECK(r::Free(p) == r::kSuccess);
  CHECK(r::ReleaseMemoryPool() == r::kSuccess);
}
}  // namespace

int main(int argc, char** argv) {
  contracts();
#ifdef _WIN32
  _putenv_s("INFINIRT_MEMORY_POLICY", "");
  _putenv_s("INFINIRT_ARENA_BYTES", "");
#else
  unsetenv("INFINIRT_MEMORY_POLICY");
  unsetenv("INFINIRT_ARENA_BYTES");
#endif
  Device d(test::RunHostTests(argc, argv)
               ? Device::Type::kCpu
               : r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(d.type())) return status;
  lifecycle(d);
}
