#include <infini/rt/device_guard.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>

#include <array>
#include <iostream>
#include <stdexcept>

#include "device_probe.h"
#include "test_helper.h"

namespace {
using namespace infini::rt;

void Check(runtime::Error status) {
  if (status != runtime::kSuccess)
    throw std::runtime_error("runtime error " + std::to_string(status));
}

void TestSharedCapture(test::TestContext& context) {
  DeviceGuard guard(Device::Type::kNvidia, 0, true);
  Device gpu(Device::Type::kNvidia, 0);
  MultiStreamMemoryPool arena(gpu, {MemoryPoolPolicy::Arena, 8192});
  ReusableMemoryPool client(gpu);
  auto* base = client.allocate(4096);
  client.deallocate(base);
  client.begin_pin_mode();
  Check(runtime::StreamBeginCapture(
      client.stream(), runtime::StreamCaptureMode::kStreamCaptureModeRelaxed));
  auto* ptr = client.allocate(512);
  bool rejected = false;
  try {
    client.allocate(4096);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  context.Expect(rejected, "Untouched capacity must not mask a capture miss.");
  Check(runtime::MemsetAsync(ptr, 17, 512, client.stream()));
  client.deallocate(ptr);
  runtime::Graph graph{};
  Check(runtime::StreamEndCapture(client.stream(), &graph));
  auto lease = client.commit_pin_mode();
  context.Expect(ptr == base && arena.stats().active_bytes == 512,
                 "Graph pins must retain only the used slice.");
  auto* tail = arena.allocate(3584, client.stream());
  runtime::GraphExec exec{};
  Check(runtime::GraphInstantiate(&exec, graph));
  Check(runtime::GraphLaunch(exec, client.stream()));
  Check(runtime::StreamSynchronize(client.stream()));
  unsigned char value = 0;
  Check(runtime::Memcpy(&value, ptr, 1, runtime::kMemcpyDeviceToHost));
  context.Expect(value == 17 && tail == ptr + 512,
                 "Invalid pinned graph range.");
  Check(runtime::GraphExecDestroy(exec));
  Check(runtime::GraphDestroy(graph));
  arena.release(tail);
  lease.reset();
  context.Expect(arena.stats().largest_free == 8192,
                 "Graph slices did not merge.");
}

void TestCapture(test::TestContext& context) {
  DeviceGuard guard(Device::Type::kNvidia, 0, true);
  ReusableMemoryPool pool(Device{Device::Type::kNvidia, 0},
                          MemoryPoolPolicy::OnDemand);
  auto* upper = pool.allocate(2 << 20);
  auto* cached = pool.allocate(32);
  pool.deallocate(upper);
  auto* exact = pool.allocate_exact(32);
  pool.deallocate(cached);
  pool.deallocate(exact);
  Check(runtime::StreamSynchronize(pool.stream()));

  pool.begin_pin_mode();
  Check(runtime::StreamBeginCapture(
      pool.stream(), runtime::StreamCaptureMode::kStreamCaptureModeRelaxed));
  auto* smaller = pool.allocate((1 << 20) + 256);
  context.Expect(smaller == upper, "Capture must reuse prewarmed capacity.");
  auto* reused = pool.allocate(32);
  auto* reused_exact = pool.allocate_exact(32);
  auto* tail = pool.allocate((1 << 20) - 256);
  context.Expect(tail == upper + (1 << 20) + 256,
                 "The remainder of a prewarmed allocation must stay usable.");
  context.Expect(reused == cached && reused_exact == exact,
                 "Capture must still reuse cached blocks.");
  for (bool exact_request : {false, true}) {
    bool rejected = false;
    try {
      auto* unexpected =
          exact_request ? pool.allocate_exact(1024) : pool.allocate(64 * 1024);
      pool.deallocate(unexpected);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    context.Expect(rejected, "Capture must reject a pool cache miss.");
  }
  // A rejected allocation must leave capture usable, not invalidated.
  Check(runtime::MemsetAsync(reused, 42, 32, pool.stream()));
  Check(runtime::MemsetAsync(reused_exact, 17, 32, pool.stream()));
  pool.deallocate(tail);
  pool.deallocate(smaller);
  pool.deallocate(reused);
  pool.deallocate(reused_exact);
  runtime::Graph graph = nullptr;
  Check(runtime::StreamEndCapture(pool.stream(), &graph));
  auto lease = pool.commit_pin_mode();
  runtime::GraphExec exec = nullptr;
  Check(runtime::GraphInstantiate(&exec, graph));
  for (int replay = 0; replay < 3; ++replay) {
    Check(runtime::MemsetAsync(cached, 0, 32, pool.stream()));
    Check(runtime::MemsetAsync(exact, 0, 32, pool.stream()));
    Check(runtime::GraphLaunch(exec, pool.stream()));
    Check(runtime::StreamSynchronize(pool.stream()));
    std::array<unsigned char, 32> result{};
    Check(runtime::Memcpy(result.data(), cached, result.size(),
                          runtime::kMemcpyDeviceToHost));
    for (auto value : result)
      context.Expect(value == 42, "Replayed size-class buffer must be valid.");
    Check(runtime::Memcpy(result.data(), exact, result.size(),
                          runtime::kMemcpyDeviceToHost));
    for (auto value : result)
      context.Expect(value == 17, "Replayed exact buffer must be valid.");
  }
  Check(runtime::GraphExecDestroy(exec));
  Check(runtime::GraphDestroy(graph));
  lease.reset();
  pool.trim();

  // Pin mode alone is LM recording, not native CUDA stream capture.
  pool.begin_pin_mode();
  auto* outside_capture = pool.allocate(64 * 1024);
  pool.deallocate(outside_capture);
  pool.cancel_pin_mode();
  pool.trim();
}
}  // namespace

int main() {
  test::TestContext context;
  if (int status = test::ProbeDevices(Device::Type::kNvidia)) return status;
  try {
    TestCapture(context);
    TestSharedCapture(context);
  } catch (const std::exception& error) {
    context.Expect(false, error.what());
  }
  return context.ExitCode();
}
