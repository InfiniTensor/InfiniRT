// Host throughput of allocation + release, with no kernels or device copies.
// One explicit stream per worker. Compare the shared pool, client accounting,
// and a control with private OnDemand managers. Initialization is untimed.
#include <infini/rt/device_guard.h>
#include <infini/rt/memory_manager.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
using Clock = std::chrono::steady_clock;
constexpr size_t bytes = 65536;

void check(r::Error status) {
  if (status != r::kSuccess)
    throw std::runtime_error("scaling runtime error " + std::to_string(status));
}

template <class F>
void measure(Device d, const char* name, int workers, F operation,
             int count = 20000) {
  std::vector<double> samples;
  for (int trial = 0; trial < 5; ++trial) {
    std::atomic<int> ready{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> threads;
    std::vector<Clock::time_point> finish(workers);
    for (int i = 0; i < workers; ++i) {
      threads.emplace_back([&, i] {
        DeviceGuard guard(d.type(), d.index(), true);
        for (int j = 0; j < std::min(512, count); ++j) operation(i);
        ++ready;
        while (!start.load()) std::this_thread::yield();
        for (int j = 0; j < count; ++j) operation(i);
        finish[i] = Clock::now();
      });
    }
    while (ready.load() != workers) std::this_thread::yield();
    auto begin = Clock::now();
    start = true;
    for (auto& thread : threads) thread.join();
    auto elapsed = *std::max_element(finish.begin(), finish.end()) - begin;
    double ns = std::chrono::duration<double, std::nano>(elapsed).count();
    samples.push_back(ns / (workers * count));
  }
  std::sort(samples.begin(), samples.end());
  std::printf(
      "SCALING mode=%s workers=%d iterations=%d wall_ns_per_pair=%.2f min=%.2f "
      "max=%.2f\n",
      name, workers, count, samples[2], samples.front(), samples.back());
}
}  // namespace

int main() {
  Device d(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(d.type())) return status;
  DeviceGuard guard(d.type(), d.index(), true);
  std::vector<r::Stream> streams(4);
  for (auto& s : streams) check(r::StreamCreate(&s));
  {
    MemoryPoolOptions options{MemoryPoolPolicy::Arena, 16 << 20};
    MultiStreamMemoryPool bare(d, options);
    MemoryManager arena(d, options);
    std::vector<MemoryClient> shared, local;
    std::vector<MemoryManager> caches;
    for (auto s : streams) {
      shared.push_back(arena.bind("worker", s));
      caches.emplace_back(d, MemoryPoolOptions{MemoryPoolPolicy::OnDemand});
      local.push_back(caches.back().bind("worker", s));
    }
    auto pair = [](const MemoryClient& client) {
      auto* p = client.allocate_raw(bytes);
      client.release(p);
    };
    for (int workers : {1, 2, 4}) {
      measure(d, "pool", workers, [&](int i) {
        auto* p = bare.allocate(bytes, streams[i]);
        bare.release(p);
      });
      measure(d, "client", workers, [&](int i) { pair(shared[i]); });
      measure(d, "lease", workers,
              [&](int i) { auto owner = shared[i].allocate_shared(bytes); });
      measure(d, "private_cache", workers, [&](int i) { pair(local[i]); });
    }
    // Also measure returning to serial execution after several threads
    // contend for one client, stream and accounting list.
    measure(d, "shared_client", 4, [&](int) { pair(shared[0]); });
    measure(d, "return_raw", 1, [&](int) { pair(shared[0]); });
    measure(d, "return_lease", 1,
            [&](int) { auto owner = shared[0].allocate_shared(bytes); });
    MemoryManager direct(d, {MemoryPoolPolicy::Direct});
    auto raw = direct.bind("direct", streams.front());
    measure(d, "direct", 1, [&](int) { pair(raw); }, 200);
    direct.retire_stream(streams.front());
    for (size_t i = 0; i < streams.size(); ++i) {
      arena.retire_stream(streams[i]);
      caches[i].retire_stream(streams[i]);
      if (caches[i].stats().active_allocations ||
          shared[i].stats().live_bytes || local[i].stats().live_bytes)
        return 1;
    }
    if (arena.stats().active_allocations || direct.stats().active_allocations)
      return 1;
  }
  for (auto s : streams) check(r::StreamDestroy(s));
}
