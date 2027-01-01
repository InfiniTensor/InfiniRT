#include <infini/rt/device_guard.h>
#include <infini/rt/reusable_memory_pool.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "test_helper.h"

namespace {
using namespace infini::rt;
#ifdef TEST_ILUVATAR_SLABS
constexpr auto kSlabDevice = Device::Type::kIluvatar;
#else
constexpr auto kSlabDevice = Device::Type::kAscend;
#endif
void Check(runtime::Error status) {
  if (status != runtime::kSuccess)
    throw std::runtime_error("Device memory operation failed");
}

void TestSlabs(test::TestContext& context) {
  DeviceGuard guard(kSlabDevice, 0, true);
  ReusableMemoryPool pool(Device{kSlabDevice, 0});
  constexpr std::size_t size = 1u << 20;
  std::vector<std::byte*> blocks;
  // Allocate across slabs, then keep some addresses pinned while trimming
  // adjacent slices. No graph may lose its backing storage before lease drop.
  for (int i = 0; i < 36; ++i) {
    auto* ptr = pool.allocate(size);
    context.Expect(reinterpret_cast<uintptr_t>(ptr) % 512 == 0,
                   "Pool address was not aligned.");
    Check(runtime::MemsetAsync(ptr, i + 1, size, pool.stream()));
    blocks.push_back(ptr);
  }
  Check(runtime::StreamSynchronize(pool.stream()));
  context.Expect(reinterpret_cast<uintptr_t>(blocks[1]) ==
                     reinterpret_cast<uintptr_t>(blocks[0]) + size + 512,
                 "First two blocks should share a slab.");
  pool.begin_pin_mode();
  for (size_t i = 0; i < blocks.size(); i += 2)
    context.Expect(pool.retain_for_capture(blocks[i]),
                   "Capture retention failed.");
  auto lease = pool.commit_pin_mode();
  for (auto* block : blocks) pool.deallocate(block);
  pool.trim();
  context.ExpectEqual(pool.pinned_bytes(), size * (blocks.size() / 2),
                      "Only live graph blocks should count as pinned.");
  std::vector<unsigned char> bytes(size);
  for (size_t i = 0; i < blocks.size(); i += 2) {
    auto* ptr = blocks[i];
    context.ExpectEqual(pool.retain_allocation(ptr), size,
                        "Invalid retained size.");
    Check(
        runtime::Memcpy(bytes.data(), ptr, size, runtime::kMemcpyDeviceToHost));
    context.Expect(
        std::all_of(bytes.begin(), bytes.end(),
                    [i](unsigned char value) { return value == i + 1; }),
        "Pinned block changed after trim.");
    pool.deallocate(ptr);
  }
  lease.reset();
  pool.trim();
  context.ExpectEqual(pool.pinned_bytes(), size_t{0}, "Leaked capture pins.");
  auto* ptr = pool.allocate(1);
  pool.deallocate(ptr);
  pool.trim();
}
}  // namespace

int main() {
  test::TestContext context;
  int count = 0;
  if (runtime::GetDeviceCount(kSlabDevice, &count) !=
          runtime::kSuccess ||
      count == 0) {
    std::cout << "Skipping pool test without a matching device.\n";
    return 0;
  }
  try {
    TestSlabs(context);
  } catch (const std::exception& error) {
    context.Expect(false, error.what());
  }
  return context.ExitCode();
}
