// Compile against master, then run the same executable with either library.
#include <infini/rt.h>
#include <pthread.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "../device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;
using Clock = std::chrono::steady_clock;
constexpr int kBytes = 64 * 1024;
constexpr int kRounds = 5;

void check(r::Error error) {
  if (error == r::kSuccess) return;
  std::fprintf(stderr, "runtime status %d\n", int(error));
  std::abort();
}

enum class Phase { Eager, Drained, PeerPending };
struct Worker {
  int device;
  Phase phase;
  pthread_barrier_t& barrier;
  double times[4][kRounds]{};

  void operator()() {
    set_runtime_device_type(Device::Type::kHygon);
    check(r::SetDevice(device));
    void *src = nullptr, *dst = nullptr;
    check(r::Malloc(&src, kBytes));
    check(r::Malloc(&dst, kBytes));
    r::Stream stream{};
    check(r::StreamCreate(&stream));
    r::Graph graph{};
    r::GraphExec exec{};
    if (phase != Phase::Eager) {
      check(r::MemsetAsync(src, 42, kBytes, stream));
      check(r::StreamSynchronize(stream));
      check(r::StreamBeginCapture(
          stream, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
      check(r::MemcpyAsync(dst, src, kBytes, r::kMemcpyDeviceToDevice, stream));
      check(r::StreamEndCapture(stream, &graph));
      check(r::GraphInstantiate(&exec, graph));
      check(r::GraphLaunch(exec, stream));
      if (phase == Phase::Drained || device == 0)
        check(r::StreamSynchronize(stream));
    }
    // Leave a pending batch on the peer throughout the measurements.
    pthread_barrier_wait(&barrier);
    if (phase != Phase::PeerPending || device == 0) measure(src, stream);
    pthread_barrier_wait(&barrier);
    if (phase != Phase::Eager) {
      check(r::StreamSynchronize(stream));
      verify(dst, kBytes, 42);
      check(r::GraphExecDestroy(exec));
      check(r::GraphDestroy(graph));
    }
    check(r::StreamDestroy(stream));
    check(r::Free(dst));
    check(r::Free(src));
  }

  std::array<unsigned char, kBytes> host{};
  void verify(void* ptr, int bytes, int value) {
    check(r::Memcpy(host.data(), ptr, bytes, r::kMemcpyDeviceToHost));
    validate(bytes, value);
  }
  void validate(int bytes, int value) {
    if (!std::all_of(host.begin(), host.begin() + bytes,
                     [value](unsigned char c) { return c == value; }))
      std::abort();
  }
  void measure(void* src, r::Stream stream) {
    for (int op = 0; op < 4; ++op) {
      const int count = op < 2 ? 10000 : 600;
      const int bytes = op == 2 ? 4 : kBytes;
      for (int i = -1; i < kRounds; ++i) {
        const int value = 10 + device * 50 + op * 8 + i;
        check(r::MemsetAsync(src, value, bytes, stream));
        check(r::StreamSynchronize(stream));
        if (phase != Phase::PeerPending) pthread_barrier_wait(&barrier);
        const auto start = Clock::now();
        for (int j = 0; j < count; ++j) {
          if (op == 0)
            check(r::DeviceSynchronize());
          else if (op == 1)
            check(r::StreamSynchronize(nullptr));
          else
            check(r::Memcpy(host.data(), src, bytes, r::kMemcpyDeviceToHost));
        }
        const auto elapsed = Clock::now() - start;
        if (phase != Phase::PeerPending) pthread_barrier_wait(&barrier);
        if (op >= 2) validate(bytes, value);
        if (i >= 0)
          times[op][i] =
              std::chrono::duration<double, std::micro>(elapsed).count() /
              count;
      }
    }
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  Phase phase;
  if (!std::strcmp(argv[1], "eager"))
    phase = Phase::Eager;
  else if (!std::strcmp(argv[1], "drained"))
    phase = Phase::Drained;
  else if (!std::strcmp(argv[1], "peer"))
    phase = Phase::PeerPending;
  else
    return 1;
  int count;
  if (int status = test::ProbeDevices(Device::Type::kHygon, count))
    return status;
  if (count < 2) return 77;
  set_runtime_device_type(Device::Type::kHygon);
  pthread_barrier_t barrier;
  if (pthread_barrier_init(&barrier, nullptr, 2)) return 2;
  Worker a{0, phase, barrier}, b{1, phase, barrier};
  std::thread peer([&] { b(); });
  a();
  peer.join();
  pthread_barrier_destroy(&barrier);
  const char* names[] = {"device", "default", "d2h4", "d2h64k"};
  for (int op = 0; op < 4; ++op) {
    for (int i = 0; i < kRounds; ++i)
      std::printf("%s %s %d %.7f\n", argv[1], names[op], i,
                  std::max(a.times[op][i], b.times[op][i]));
  }
}
