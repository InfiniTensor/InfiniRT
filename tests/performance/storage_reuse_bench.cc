#include <infini/rt/device_guard.h>
#include <infini/rt/execution.h>
#include <infini/rt/extensions.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;

void check(r::Error status) {
  if (status != r::kSuccess)
    throw std::runtime_error("device operation failed");
}

void run(Device device, int sizes, int workers, int samples,
         std::atomic<std::size_t>& arrived) {
  DeviceGuard guard(device.type(), device.index(), true);
  r::Stream stream{};
  check(r::StreamCreate(&stream));
  {
    ExecutionContext ctx{device, stream, 1};
    CompletionQueue first(ctx), second(ctx);
    std::size_t phase = 0;
    auto rendezvous = [&] {
      const auto goal = ++phase * workers;
      ++arrived;
      while (arrived.load() < goal) std::this_thread::yield();
    };
    double total_miss = 0, total_hit = 0;
    for (int round = 0; round <= samples; ++round) {
      Resources pending[2];
      std::vector<const void*> addresses;
      auto bytes = [](int i) { return 512 * (std::size_t(i) + 1); };
      for (int i = 0; i < sizes; ++i) {
        auto block = Storage::allocate(device, bytes(i));
        addresses.push_back(block.data());
        pending[i % 2].hold(block);
      }
      first.submit_async(std::move(pending[0]), [] {}).wait();
      second.submit_async(std::move(pending[1]), [] {}).wait();

      std::vector<Storage> misses, hits;
      auto measure = [&](std::vector<Storage>& blocks, int offset) {
        blocks.reserve(sizes);
        rendezvous();
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        for (int i = 0; i < sizes; ++i)
          blocks.push_back(Storage::allocate(device, bytes(i) + offset));
        auto elapsed = std::chrono::duration<double>(Clock::now() - start);
        rendezvous();
        return elapsed.count() * 1e9 / sizes;
      };
      const auto miss = measure(misses, 1);
      const auto hit = measure(hits, 0);
      for (int i = 0; i < sizes; ++i)
        if (hits[i].data() != addresses[i] || hits[i].device() != device)
          throw std::runtime_error("incorrect cross-queue reuse");
      if (round) {
        total_miss += miss;
        total_hit += hit;
      }
      first.drain();
      second.drain();
    }
    std::printf("device=%d sizes=%d samples=%d miss_ns=%.1f hit_ns=%.1f\n",
                device.index(), sizes, samples, total_miss / samples,
                total_hit / samples);
  }
  check(r::StreamDestroy(stream));
}
}  // namespace

int main(int argc, char** argv) {
  const int sizes = argc > 1 ? std::stoi(argv[1]) : 64;
  const int workers = argc > 2 ? std::stoi(argv[2]) : 2;
  const int samples = argc > 3 ? std::stoi(argv[3]) : 5;
  if (sizes < 2 || workers < 1 || samples < 1) return 2;
  const auto type = r::generated_detail::kDefaultDeviceType;
  int devices;
  if (int status = test::ProbeDevices(type, devices)) return status;
  if (devices < workers) return 77;
  for (int i = 0; i < workers; ++i) {
    DeviceGuard guard(type, i, true);
    if (!r::GetExtensionCapabilities().current_context) return 77;
  }
  std::atomic<std::size_t> arrived{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < workers; ++i)
    threads.emplace_back(run, Device(type, i), sizes, workers, samples,
                         std::ref(arrived));
  for (auto& thread : threads) thread.join();
}
