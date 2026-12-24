// Deliberately use the original managed Tensor ABI so the same executable
// can measure a baseline library as well as the new implementation.
#include <infini/rt/device_guard.h>
#include <infini/rt/memory_manager.h>
#include <infini/rt/tensor.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "../device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
template <class F>
void measure(const char* op, F work) {
  constexpr int count = 50000;
  std::array<double, 5> times{};
  for (int i = 0; i < 512; ++i) work();
  for (auto& ns : times) {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < count; ++i) work();
    ns = std::chrono::duration<double, std::nano>(
             std::chrono::steady_clock::now() - start)
             .count() /
         count;
  }
  std::sort(times.begin(), times.end());
  std::printf("TENSOR_BENCH op=%s count=%d ns=%.3f\n", op, count, times[2]);
}
void consume(const Tensor& t) {
  const void* volatile data = t.view().data();
  (void)data;
}
}  // namespace
int main() {
  Device d(r::generated_detail::kDefaultDeviceType);
  if (int rc = test::ProbeDevices(d.type())) return rc;
  DeviceGuard guard(d.type(), d.index(), true);
  r::Stream s{};
  if (d.type() != Device::Type::kCpu && r::StreamCreate(&s) != r::kSuccess)
    return 1;
  {
    MemoryManager arena(d, {MemoryPoolPolicy::Arena, 4 << 20});
    auto client = arena.bind("bench", s);
    {
      Layout shape{{2, 8, 32, 64}, DataType::kFloat16, {}};
      auto x = Tensor::empty(d, shape, &client);
      measure("borrow", [&] { consume(x); });
      measure("bind", [&] { consume(Tensor::bind(x.storage(), 0, shape)); });
      measure("slice", [&] { consume(x.slice(2, 2, 16)); });
      measure("permute", [&] { consume(x.permute({0, 2, 1, 3})); });
      measure("reshape", [&] { consume(x.reshape_view({16, 2048})); });
      measure("empty", [&] { consume(Tensor::empty(d, shape, &client)); });
      if (client.stats().live_allocations != 1 ||
          arena.stats().active_allocations != 1)
        return 1;
    }
    if (client.stats().live_bytes || arena.stats().active_allocations) return 1;
    if (s) arena.retire_stream(s);
  }
  if (s && r::StreamDestroy(s) != r::kSuccess) return 1;
}
