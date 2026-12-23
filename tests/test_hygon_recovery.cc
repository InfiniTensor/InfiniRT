#include <cuda_runtime.h>
#include <dlfcn.h>
#include <infini/rt.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>

namespace {
namespace r = infini::rt::runtime;
#define CHECK(expr)                                           \
  do {                                                        \
    if (!(expr)) {                                            \
      std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
      std::abort();                                           \
    }                                                         \
  } while (false)
#define OK(call) CHECK(static_cast<int>(call) == 0)

thread_local bool hide_driver = false;
thread_local bool fail_table = false;
thread_local int launches = 0;
thread_local cudaStream_t watched = nullptr;
thread_local int attempts = 0;
thread_local int failures = 0;
}  // namespace

// Bind InfiniRT to its immediate-marker fallback without replacing the SDK.
extern "C" void* dlopen(const char* name, int flags) noexcept {
  if (hide_driver && name && std::strcmp(name, "libcuda.so.1") == 0)
    return nullptr;
  static auto open =
      reinterpret_cast<decltype(&dlopen)>(dlsym(RTLD_NEXT, "dlopen"));
  CHECK(open);
  return open(name, flags);
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  if (fail_table) {
    fail_table = false;
    return nullptr;
  }
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}

extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t exec,
                                       cudaStream_t stream) {
  static auto launch = reinterpret_cast<decltype(&cudaGraphLaunch)>(
      dlsym(RTLD_NEXT, "cudaGraphLaunch"));
  CHECK(launch);
  ++launches;
  return launch(exec, stream);
}

extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  static auto record = reinterpret_cast<decltype(&cudaEventRecord)>(
      dlsym(RTLD_NEXT, "cudaEventRecord"));
  CHECK(record);
  if (watched && stream == watched) {
    ++attempts;
    if (failures) {
      --failures;
      return cudaErrorMemoryAllocation;
    }
  }
  return record(event, stream);
}

namespace {
struct Replay {
  cudaStream_t stream{};
  void* data{};
  r::Graph graph{};
  r::GraphExec exec{};

  explicit Replay(unsigned flags) {
    OK(cudaStreamCreateWithFlags(&stream, flags));
    OK(r::Malloc(&data, 64));
    OK(r::StreamBeginCapture(
        stream, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
    OK(r::MemsetAsync(data, 77, 64, stream));
    OK(r::StreamEndCapture(stream, &graph));
    OK(r::GraphInstantiate(&exec, graph));
  }
  ~Replay() {
    OK(r::GraphExecDestroy(exec));
    OK(r::GraphDestroy(graph));
    OK(r::Free(data));
    OK(r::StreamDestroy(stream));
  }
};

void retry_initialization(Replay& a, Replay& b) {
  fail_table = true;
  CHECK(r::GraphLaunch(a.exec, a.stream) == cudaErrorMemoryAllocation);
  CHECK(!fail_table && !launches);

  // Race two callers after the failed initialization. Each should submit
  // exactly its own work once, without replaying the rejected launch.
  std::atomic<int> ready{0};
  auto submit = [&](Replay& replay) {
    infini::rt::set_runtime_device_type(infini::rt::Device::Type::kHygon);
    OK(r::SetDevice(0));
    ++ready;
    while (ready.load() < 2) std::this_thread::yield();
    OK(r::GraphLaunch(replay.exec, replay.stream));
    CHECK(launches == 1);
    OK(r::StreamSynchronize(replay.stream));
  };
  std::thread other([&] { submit(b); });
  submit(a);
  other.join();
}

void retry_marker(Replay& replay, bool blocking, bool device_sync) {
  void* unrelated{};
  OK(r::Malloc(&unrelated, 64));
  OK(r::Memset(unrelated, 36, 64));
  OK(r::Memset(replay.data, 0, 64));
  OK(r::DeviceSynchronize());

  watched = replay.stream;
  attempts = launches = 0;
  failures = 2;
  CHECK(r::GraphLaunch(replay.exec, watched) == cudaErrorMemoryAllocation);
  CHECK(attempts == 1 && launches == 1);
  unsigned char value = 0;
  if (blocking) {
    CHECK(r::StreamSynchronize(nullptr) == cudaErrorMemoryAllocation);
    OK(r::StreamSynchronize(cudaStreamLegacy));
  } else {
    OK(r::StreamSynchronize(nullptr));
    OK(r::StreamSynchronize(cudaStreamLegacy));
    OK(r::Memcpy(&value, unrelated, 1, r::kMemcpyDeviceToHost));
    CHECK(value == 36 && attempts == 1 && failures == 1);
    auto sync = [&] {
      return device_sync ? r::DeviceSynchronize()
                         : r::StreamSynchronize(watched);
    };
    CHECK(sync() == cudaErrorMemoryAllocation);
    OK(sync());
  }
  CHECK(attempts == 3 && !failures);
  OK(r::DeviceSynchronize());
  OK(r::StreamSynchronize(watched));
  CHECK(attempts == 3 && launches == 1);
  OK(r::Memcpy(&value, replay.data, 1, r::kMemcpyDeviceToHost));
  CHECK(value == 77);
  watched = nullptr;
  OK(r::Free(unrelated));
}
}  // namespace

int main() {
  infini::rt::set_runtime_device_type(infini::rt::Device::Type::kHygon);
  OK(r::SetDevice(0));
  hide_driver = true;
  CHECK(!r::GetExtensionCapabilities().current_context);
  hide_driver = false;
  Replay a(cudaStreamNonBlocking), b(cudaStreamDefault);
  retry_initialization(a, b);
  retry_marker(a, false, false);
  retry_marker(a, false, true);
  retry_marker(b, true, false);
}
