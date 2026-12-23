#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <infini/rt.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <thread>

extern "C" cudaError_t plugin_launch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t plugin_sync(cudaStream_t);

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

// Observe real SDK submissions independently of which DSO made the call.
// A wrong batch table often returns correct bytes by chance.
thread_local int records = 0;
thread_local bool fail_record = false;
thread_local CUcontext last_context = nullptr;
}  // namespace

extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  static auto record = reinterpret_cast<decltype(&cudaEventRecord)>(
      dlsym(RTLD_NEXT, "cudaEventRecord"));
  CHECK(record);
  if (fail_record) {
    fail_record = false;
    return cudaErrorMemoryAllocation;
  }
  const auto status = record(event, stream);
  if (status == cudaSuccess) {
    ++records;
    OK(cuCtxGetCurrent(&last_context));
  }
  return status;
}

namespace {
struct CopyGraph {
  std::array<unsigned char, 65536> bytes{};
  cudaStream_t stream{};
  void *src{}, *dst{};
  r::Graph graph{};
  r::GraphExec exec{};

  explicit CopyGraph(unsigned flags) {
    OK(cudaStreamCreateWithFlags(&stream, flags));
    OK(r::Malloc(&src, bytes.size()));
    OK(r::Malloc(&dst, bytes.size()));
    OK(r::StreamBeginCapture(
        stream, r::StreamCaptureMode::kStreamCaptureModeThreadLocal));
    OK(r::MemcpyAsync(dst, src, bytes.size(), r::kMemcpyDeviceToDevice,
                      stream));
    OK(r::StreamEndCapture(stream, &graph));
    OK(r::GraphInstantiate(&exec, graph));
  }
  ~CopyGraph() {
    OK(r::GraphExecDestroy(exec));
    OK(r::GraphDestroy(graph));
    OK(r::Free(src));
    OK(r::Free(dst));
    OK(r::StreamDestroy(stream));
  }
  void verify(unsigned char value) {
    OK(cudaMemcpy(bytes.data(), dst, bytes.size(), cudaMemcpyDeviceToHost));
    CHECK(std::all_of(bytes.begin(), bytes.end(),
                      [=](auto b) { return b == value; }));
  }
};

void plugin_boundaries(unsigned flags) {
  CopyGraph copy(flags);
  for (int i = 1; i <= 128; ++i) {
    OK(r::MemsetAsync(copy.src, i, copy.bytes.size(), copy.stream));
    records = 0;
    if (i % 2) {
      OK(plugin_launch(static_cast<cudaGraphExec_t>(copy.exec), copy.stream));
      OK(r::StreamSynchronize(copy.stream));
    } else {
      OK(r::GraphLaunch(copy.exec, copy.stream));
      OK(plugin_sync(copy.stream));
    }
    CHECK(records == 1);
    copy.verify(i);
  }
}

void retry_context() {
  CUdevice device{};
  CUcontext a{}, b{}, popped{};
  OK(cuDeviceGet(&device, 0));
  OK(cuCtxCreate(&a, 0, device));
  OK(cuCtxCreate(&b, 0, device));
  OK(cuCtxPopCurrent(&popped));
  CHECK(popped == b && a != b);
  {
    CopyGraph copy(cudaStreamDefault);
    for (cudaStream_t s : std::array<cudaStream_t, 3>{nullptr, cudaStreamLegacy,
                                                      cudaStreamPerThread}) {
      OK(r::Memset(copy.src, 83, copy.bytes.size()));
      records = 0;
      fail_record = true;
      CHECK(r::GraphLaunch(copy.exec, s) == cudaErrorMemoryAllocation);
      CHECK(!fail_record && !records);
      OK(cuCtxPushCurrent(b));
      OK(r::DeviceSynchronize());
      CHECK(!records);
      OK(cuCtxPopCurrent(&popped));
      CHECK(popped == b);
      if (s == cudaStreamPerThread) {
        std::thread other([a] {
          infini::rt::set_runtime_device_type(infini::rt::Device::Type::kHygon);
          OK(r::SetDevice(0));
          OK(cuCtxPushCurrent(a));
          CHECK(r::DeviceSynchronize() == cudaErrorNotReady);
          CHECK(!records);
          CUcontext previous{};
          OK(cuCtxPopCurrent(&previous));
          CHECK(previous == a);
        });
        other.join();
      }
      OK(r::DeviceSynchronize());
      CHECK(records == 1 && last_context == a);
      OK(r::DeviceSynchronize());
      CHECK(records == 1);
      copy.verify(83);
    }
  }
  OK(cuCtxDestroy(b));
  OK(cuCtxDestroy(a));
}
}  // namespace

int main() {
  infini::rt::set_runtime_device_type(infini::rt::Device::Type::kHygon);
  OK(cuInit(0));
  OK(r::SetDevice(0));
  plugin_boundaries(cudaStreamDefault);
  plugin_boundaries(cudaStreamNonBlocking);
  retry_context();
}
