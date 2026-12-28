// Build against each revision's shared InfiniRT with -rdynamic on Linux.
// Run with 0 for validation, a positive iteration count for measurements.
// Pass <count> arena handoff to force two streams to share a single block.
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
  size_t records, queries, waits, syncs, creates, destroys;
} counts{};
}  // namespace

Error EventCreate(Event* event) {
  ++counts.creates;
  return Backend::EventCreate(reinterpret_cast<Backend::Event*>(event));
}
Error EventCreateWithFlags(Event* event, unsigned flags) {
  ++counts.creates;
  return Backend::EventCreateWithFlags(reinterpret_cast<Backend::Event*>(event),
                                       flags);
}
Error EventDestroy(Event event) {
  ++counts.destroys;
  return Backend::EventDestroy(static_cast<Backend::Event>(event));
}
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

constexpr size_t handoff_rounds = 16;
// Each stream reads its predecessor's write before overwriting it. Queue
// the entire chain before synchronizing, including on SDKs that implement
// MemsetAsync as a synchronous operation on a different stream.
void validate_handoff(Device device, MultiStreamMemoryPool& pool, r::Stream a,
                      r::Stream b) {
  constexpr size_t rounds = handoff_rounds;
  auto source = Storage::allocate(device, 2 * bytes);
  auto result = Storage::allocate(device, rounds * bytes);
  auto* patterns = static_cast<std::byte*>(const_cast<void*>(source.data()));
  auto* snapshots = static_cast<std::byte*>(const_cast<void*>(result.data()));
  check(r::Memset(patterns, 17, bytes));
  check(r::Memset(patterns + bytes, 93, bytes));
  auto* first = pool.allocate(bytes, a);
  check(r::MemcpyAsync(first, patterns, bytes, r::kMemcpyDeviceToDevice, a));
  pool.release(first);
  for (size_t i = 0; i < rounds; ++i) {
    auto stream = i % 2 ? a : b;
    auto* data = pool.allocate(bytes, stream);
    if (data != first) throw std::runtime_error("handoff address changed");
    check(r::MemcpyAsync(snapshots + i * bytes, data, bytes,
                         r::kMemcpyDeviceToDevice, stream));
    check(r::MemcpyAsync(data, patterns + ((i + 1) % 2) * bytes, bytes,
                         r::kMemcpyDeviceToDevice, stream));
    pool.release(data);
  }
  check(r::StreamSynchronize(a));
  check(r::StreamSynchronize(b));
  std::vector<unsigned char> output(bytes);
  for (size_t i = 0; i < rounds; ++i) {
    check(r::Memcpy(output.data(), snapshots + i * bytes, bytes,
                    r::kMemcpyDeviceToHost));
    if (!std::all_of(output.begin(), output.end(),
                     [i](auto x) { return x == (i % 2 ? 93 : 17); }))
      throw std::runtime_error("incorrect data at handoff " +
                               std::to_string(i));
  }
}

void validate(Device device, r::Stream a, r::Stream b,
              MemoryPoolOptions options) {
  if (a != b && options.policy == MemoryPoolPolicy::Arena &&
      options.capacity_bytes == bytes) {
    // Include the patterns and snapshots. Exactly one slice remains for
    // handoff after the Storage allocations join the same reservation.
    options.capacity_bytes += (2 + handoff_rounds) * bytes;
    MultiStreamMemoryPool pool(device, options);
    validate_handoff(device, pool, a, b);
    pool.trim();
    check(r::ReleaseMemoryPool());
    return;
  }
  MultiStreamMemoryPool pool(device, options);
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
             int count, MemoryPoolOptions options, bool mixed = false) {
  if (!count) {
    validate(device, a, b, options);
    std::printf("PASS mode=%s\n", mode);
    return;
  }
  MultiStreamMemoryPool pool(device, options);
  auto run = [&](int n) {
    if (mixed) {
      constexpr size_t sizes[] = {2 * bytes, 1024,      2 * bytes, 4096,
                                  65536,     bytes / 2, 2 * bytes, 8192};
      for (int i = 0; i < n; ++i) pool.allocate_shared(sizes[i % 8], a);
      return;
    }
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
  check(r::StreamSynchronize(a));
  if (b != a) check(r::StreamSynchronize(b));
  auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
  std::printf("RESULT mode=%s iterations=%d ns_per_op=%.3f ops_per_sec=%.3f",
              mode, count, elapsed * 1e9 / count, count / elapsed);
#if defined(__linux__) && !defined(INFINI_RT_BENCH_NO_COUNTERS)
  std::printf(
      " records=%zu queries=%zu waits=%zu syncs=%zu creates=%zu"
      " destroys=%zu\n",
      r::counts.records, r::counts.queries, r::counts.waits, r::counts.syncs,
      r::counts.creates, r::counts.destroys);
#else
  std::puts(" counters=off");
#endif
  pool.trim();
}
}  // namespace

int main(int argc, char** argv) {
  const int count = argc > 1 ? std::stoi(argv[1]) : 100000;
  if (count < 0 || argc > 4) return 2;
  MemoryPoolOptions options;
  std::string policy = argc > 2 ? argv[2] : "arena";
  bool handoff = argc == 4;
  if (handoff && (policy != "arena" || std::string(argv[3]) != "handoff"))
    return 2;
  options.capacity_bytes = handoff ? bytes : 8 * bytes;
  if (policy == "direct")
    options.policy = MemoryPoolPolicy::Direct;
  else if (policy == "ondemand")
    options.policy = MemoryPoolPolicy::OnDemand;
  else if (policy != "arena")
    return 2;
  std::printf("POLICY %s\n", policy.c_str());
  Device device(r::generated_detail::kDefaultDeviceType);
  if (int status = test::ProbeDevices(device.type())) return status;
  DeviceGuard guard(device.type(), device.index(), true);
  r::Stream a{}, b{};
  check(r::StreamCreate(&a));
  check(r::StreamCreate(&b));
  if (!handoff) measure("same", device, a, a, count, options);
  if (count && !handoff && policy == "arena")
    measure("mixed_shared", device, a, a, count, options, true);
  if (a != b)
    measure(handoff ? "handoff" : "ready", device, a, b, count, options);
  if (handoff && a == b) std::puts("SKIP handoff requires distinct streams");
  check(r::StreamDestroy(b));
  check(r::StreamDestroy(a));
  return handoff && a == b ? 77 : 0;
}
