#include <cuda_runtime.h>
#include <infini/rt.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../device_probe.h"
#include "hygon_replay_affinity.h"

namespace {
namespace r = infini::rt::runtime;
using Clock = std::chrono::steady_clock;
#define CHECK_RT(x)                                                \
  do {                                                             \
    auto code = (x);                                               \
    if (code != r::kSuccess) {                                     \
      fprintf(stderr, "line=%d status=%d\n", __LINE__, int(code)); \
      exit(3);                                                     \
    }                                                              \
  } while (false)

enum class Wait { Never, Once, EveryLaunch };

void run(Wait mode, bool audit, int bytes, int copies, bool nonblocking) {
  r::Stream producer{}, replay{};
  r::Event ready{};
  void *src = nullptr, *dst = nullptr;
  CHECK_RT(r::StreamCreate(&producer));
  if (nonblocking) {
    CHECK_RT(cudaStreamCreateWithFlags(&replay, cudaStreamNonBlocking));
  } else {
    CHECK_RT(r::StreamCreate(&replay));
  }
  CHECK_RT(r::EventCreate(&ready));
  CHECK_RT(r::Malloc(&src, bytes));
  CHECK_RT(r::Malloc(&dst, bytes));
  CHECK_RT(r::MemsetAsync(src, 41, bytes, producer));
  CHECK_RT(r::StreamSynchronize(producer));

  r::Graph graph{};
  r::GraphExec exec{};
  CHECK_RT(r::StreamBeginCapture(
      replay, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
  for (int copy = 0; copy < copies; copy++)
    CHECK_RT(r::MemcpyAsync(dst, src, bytes, r::kMemcpyDeviceToDevice, replay));
  CHECK_RT(r::StreamEndCapture(replay, &graph));
  CHECK_RT(r::GraphInstantiate(&exec, graph));

  auto wait = [&] {
    CHECK_RT(r::EventRecord(ready, producer));
    CHECK_RT(r::StreamWaitEvent(replay, ready, 0));
  };
  if (mode == Wait::Once) wait();
  auto step = [&] {
    if (mode == Wait::EveryLaunch) wait();
    CHECK_RT(r::GraphLaunch(exec, replay));
  };

  ReplayAffinity affinity;
  if (audit) {
    std::vector<unsigned char> output(bytes);
    for (int i = 0; i < 64; ++i) {
      CHECK_RT(r::MemsetAsync(src, i + 1, bytes,
                              mode == Wait::EveryLaunch ? producer : replay));
      step();
      CHECK_RT(r::StreamSynchronize(replay));
      CHECK_RT(r::Memcpy(output.data(), dst, bytes, r::kMemcpyDeviceToHost));
      for (auto c : output)
        if (c != i + 1) {
          fprintf(stderr, "mismatch mode=%d i=%d\n", int(mode), i);
          exit(4);
        }
    }
    affinity.Verify();
    printf("AUDIT bytes=%d copies=%d wait=%d nonblocking=%d pass\n", bytes,
           copies, int(mode), nonblocking);
  } else {
    for (int i = 0; i < 1000; i++) step();
    CHECK_RT(r::StreamSynchronize(replay));
    CHECK_RT(r::StreamSynchronize(producer));
    affinity.Verify();
    const auto start = Clock::now();
    constexpr int steps = 5000;
    for (int i = 0; i < steps; i++) step();
    const auto submitted = Clock::now();
    CHECK_RT(r::StreamSynchronize(replay));
    const auto end = Clock::now();
    affinity.Verify();
    using Us = std::chrono::duration<double, std::micro>;
    printf(
        "RESULT bytes=%d copies=%d wait=%d nonblocking=%d submit_us=%.6f "
        "total_us=%.6f\n",
        bytes, copies, int(mode), nonblocking,
        Us(submitted - start).count() / steps, Us(end - start).count() / steps);
  }

  CHECK_RT(r::GraphExecDestroy(exec));
  CHECK_RT(r::GraphDestroy(graph));
  CHECK_RT(r::Free(src));
  CHECK_RT(r::Free(dst));
  CHECK_RT(r::EventDestroy(ready));
  CHECK_RT(r::StreamDestroy(producer));
  CHECK_RT(r::StreamDestroy(replay));
}
}  // namespace

int main(int argc, char** argv) {
  bool audit = argc == 2 && std::strcmp(argv[1], "audit") == 0;
  if (!audit && (argc != 2 || std::strlen(argv[1]) != 1 || argv[1][0] < '0' ||
                 argv[1][0] > '2')) {
    std::fprintf(stderr, "usage: %s audit|0|1|2\n", argv[0]);
    return EXIT_FAILURE;
  }
  using namespace infini::rt;
  if (int status = test::ProbeDevices(Device::Type::kHygon)) return status;
  set_runtime_device_type(Device::Type::kHygon);
  CHECK_RT(r::SetDevice(0));
  const int offset = audit ? 0 : argv[1][0] - '0';
  for (int i = 0; i < 3; ++i) {
    auto mode = static_cast<Wait>((offset + i) % 3);
    for (bool nonblocking : {false, true}) {
      run(mode, audit, 64 * 1024, 1, nonblocking);
      run(mode, audit, 1024 * 1024, 8, nonblocking);
    }
  }
}
