// Build against each revision's shared InfiniRT with -rdynamic on Linux.
// Run with 0 for validation, a positive iteration count for measurements.
// Define INFINI_RT_BENCH_NO_COUNTERS to measure without interposition.
#include <infini/rt/device_guard.h>
#include <infini/rt/multistream_memory_pool.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "../device_probe.h"

#if defined(__linux__) && !defined(INFINI_RT_BENCH_NO_COUNTERS)
// The benchmark uses only the configured default device, on one host thread.
namespace infini::rt::runtime {
namespace {
using Backend = generated_detail::DefaultErrorRuntime;
struct Counts {
  size_t records, queries, waits, syncs;
} counts{};
}  // namespace

Error EventRecord(Event event, Stream stream) {
  ++counts.records;
  return Backend::EventRecord(static_cast<Backend::Event>(event), stream);
}
Error EventQuery(Event event) {
  ++counts.queries;
  return Backend::EventQuery(static_cast<Backend::Event>(event));
}
Error StreamWaitEvent(Stream stream, Event event, unsigned flags) {
  ++counts.waits;
  return Backend::StreamWaitEvent(stream, static_cast<Backend::Event>(event),
                                  flags);
}
Error EventSynchronize(Event event) {
  ++counts.syncs;
  return Backend::EventSynchronize(static_cast<Backend::Event>(event));
}
}  // namespace infini::rt::runtime
#endif

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
constexpr size_t bytes = 1 << 20;

void check(r::Error status) {
  if (status != r::kSuccess)
    throw std::runtime_error("runtime error " + std::to_string(status));
}

void validate(Device device, r::Stream a, r::Stream b) {
  MultiStreamMemoryPool pool(device);
  std::vector<unsigned char> output(bytes);
  for (int round = 1; round <= 16; ++round) {
    auto stream = round % 2 ? a : b;
    auto* data = pool.allocate(bytes, stream);
    if (device.type() == Device::Type::kCpu)
      check(r::Memset(data, round, bytes));
    else
      check(r::MemsetAsync(data, round, bytes, stream));
    check(r::StreamSynchronize(stream));
    check(r::Memcpy(output.data(), data, bytes, r::kMemcpyDeviceToHost));
    if (!std::all_of(output.begin(), output.end(),
                     [round](auto x) { return x == round; }))
      throw std::runtime_error("incorrect pooled allocation contents");
    pool.release(data);
  }
  pool.trim();
}

void measure(const char* mode, Device device, r::Stream a, r::Stream b,
             int count) {
  if (!count) {
    validate(device, a, b);
    std::printf("PASS mode=%s\n", mode);
    return;
  }
  MultiStreamMemoryPool pool(device);
  auto run = [&](int n) {
    for (int i = 0; i < n; ++i)
      pool.release(pool.allocate(bytes, i % 2 ? b : a));
  };
  run(1024);
  check(r::StreamSynchronize(a));
  if (b != a) check(r::StreamSynchronize(b));
  // No application work on either stream. Only pool operations are timed.
#if defined(__linux__) && !defined(INFINI_RT_BENCH_NO_COUNTERS)
  r::counts = {};
#endif
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  run(count);
  auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
  std::printf("RESULT mode=%s iterations=%d ns_per_op=%.3f ops_per_sec=%.3f",
              mode, count, elapsed * 1e9 / count, count / elapsed);
#if defined(__linux__) && !defined(INFINI_RT_BENCH_NO_COUNTERS)
  std::printf(" records=%zu queries=%zu waits=%zu syncs=%zu\n",
              r::counts.records, r::counts.queries, r::counts.waits,
              r::counts.syncs);
#else
  std::puts(" counters=off");
#endif
  pool.trim();
}
}  // namespace

int main(int argc, char** argv) {
  const int count = argc > 1 ? std::stoi(argv[1]) : 100000;
  if (count < 0) return 2;
  Device device(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(device.type())) return status;
  DeviceGuard guard(device.type(), device.index(), true);
  r::Stream a{}, b{};
  check(r::StreamCreate(&a));
  check(r::StreamCreate(&b));
  measure("same", device, a, a, count);
  if (a != b) measure("ready", device, a, b, count);
  check(r::StreamDestroy(b));
  check(r::StreamDestroy(a));
}
