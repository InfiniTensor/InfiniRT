#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <infini/rt.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/stream_memory_pool.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>

#include "device_probe.h"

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
thread_local int launches = 0;
thread_local int tail_creates = 0;
thread_local int event_destroys = 0;
thread_local bool fail_record = false;
thread_local CUcontext last_context = nullptr;
}  // namespace

extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t exec,
                                       cudaStream_t stream) {
  static auto launch = reinterpret_cast<decltype(&cudaGraphLaunch)>(
      dlsym(RTLD_NEXT, "cudaGraphLaunch"));
  CHECK(launch);
  ++launches;
  return launch(exec, stream);
}

extern "C" cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event,
                                                unsigned flags) {
  static auto create = reinterpret_cast<decltype(&cudaEventCreateWithFlags)>(
      dlsym(RTLD_NEXT, "cudaEventCreateWithFlags"));
  CHECK(create);
  const auto status = create(event, flags);
  if (status == cudaSuccess && (flags & cudaEventDisableTiming)) ++tail_creates;
  return status;
}

extern "C" cudaError_t cudaEventDestroy(cudaEvent_t event) {
  static auto destroy = reinterpret_cast<decltype(&cudaEventDestroy)>(
      dlsym(RTLD_NEXT, "cudaEventDestroy"));
  CHECK(destroy);
  const auto status = destroy(event);
  if (status == cudaSuccess) ++event_destroys;
  return status;
}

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
  tail_creates = event_destroys = 0;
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
    // An SDK-created stream may disappear without an RT destroy call.
    CHECK(tail_creates == i && event_destroys == i);
    copy.verify(i);
  }
}

void replay_tail_reuse() {
  CopyGraph copy(cudaStreamDefault);
  for (bool inject : {false, true}) {
    tail_creates = event_destroys = records = launches = 0;
    r::Stream stream{};
    OK(r::StreamCreate(&stream));
    for (int i = 1; i <= 32; ++i) {
      OK(r::MemsetAsync(copy.src, i, copy.bytes.size(), stream));
      OK(r::GraphLaunch(copy.exec, stream));
      if (inject && i == 16) {
        fail_record = true;
        CHECK(r::StreamSynchronize(stream) == cudaErrorMemoryAllocation);
        CHECK(!fail_record && records == i - 1 && launches == i);
      }
      OK(r::StreamSynchronize(stream));
      CHECK(records == i && launches == i);
      // A failed marker may invalidate the event. Recovery must not
      // resubmit the graph or leak either the original or its replacement.
      if (!inject) CHECK(tail_creates == 1 && event_destroys == 0);
      copy.verify(i);
    }
    OK(r::StreamDestroy(stream));
    CHECK(tail_creates == event_destroys);
    if (!inject) CHECK(event_destroys == 1);
  }
}

void saved_record() {
  using Native = r::Runtime<infini::rt::Device::Type::kHygon>;
  auto record = Native::EventRecord;
  cudaEvent_t event{};
  OK(cudaEventCreate(&event));
  OK(record(event));
  OK(cudaEventSynchronize(event));
  CopyGraph copy(cudaStreamNonBlocking);
  OK(r::MemsetAsync(copy.src, 97, copy.bytes.size(), copy.stream));
  OK(plugin_launch(static_cast<cudaGraphExec_t>(copy.exec), copy.stream));
  records = 0;
  OK(record(event, copy.stream));
  OK(cudaEventSynchronize(event));
  OK(r::StreamSynchronize(copy.stream));
  CHECK(records == 1);
  copy.verify(97);
  OK(cudaEventDestroy(event));
}

// DTK can expose the same primary context as an empty driver stack or as
// an explicitly pushed handle. Recovery must agree with CurrentGraphContext.
void retry_primary() {
  CUdevice device{};
  CUcontext primary{}, popped{};
  OK(cuDeviceGet(&device, 0));
  OK(cuDevicePrimaryCtxRetain(&primary, device));
  {
    CopyGraph copy(cudaStreamDefault);
    const auto owner = r::CurrentGraphContext(copy.stream);
    CHECK(owner.valid() && owner.context == primary);
    unsigned char value = 0;
    for (bool push_first : {false, true}) {
      for (bool device_sync : {false, true}) {
        for (auto stream :
             {cudaStream_t{}, cudaStreamLegacy, cudaStreamPerThread}) {
          OK(r::Memset(copy.src, ++value, copy.bytes.size()));
          if (push_first) OK(cuCtxPushCurrent(primary));
          records = launches = 0;
          fail_record = true;
          CHECK(r::GraphLaunch(copy.exec, stream) == cudaErrorMemoryAllocation);
          CHECK(!fail_record && records == 0 && launches == 1);
          if (push_first) {
            OK(cuCtxPopCurrent(&popped));
            CHECK(popped == primary);
          } else {
            OK(cuCtxPushCurrent(primary));
          }
          CHECK(owner.matches(r::CurrentGraphContext(copy.stream)));
          if (device_sync)
            OK(r::DeviceSynchronize());
          else
            OK(r::StreamSynchronize(stream));
          CHECK(records == 1 && launches == 1);
          if (!push_first) {
            OK(cuCtxPopCurrent(&popped));
            CHECK(popped == primary);
          }
          OK(r::DeviceSynchronize());
          CHECK(records == 1 && launches == 1);
          copy.verify(value);
        }
      }
    }
  }
  OK(cuDevicePrimaryCtxRelease(device));
}

// A warm owned stream must reject a different pushed context even when
// cudaGetDevice still reports the same ordinal.
void owned_stream_context() {
  using namespace infini::rt;
  Device d(Device::Type::kHygon, 0);
  MultiStreamMemoryPool arena(d, {MemoryPoolPolicy::Arena, 1 << 20});
  StreamMemoryPool pool(d, MemoryPoolPolicy::Arena);
  auto reuse = [&] { pool.deallocate(pool.allocate(4096)); };
  reuse();
  CUdevice device{};
  CUcontext primary{}, other{}, popped{};
  OK(cuDeviceGet(&device, 0));
  OK(cuDevicePrimaryCtxRetain(&primary, device));
  OK(cuCtxPushCurrent(primary));
  reuse();
  OK(cuCtxPopCurrent(&popped));
  CHECK(popped == primary);
  OK(cuCtxCreate(&other, 0, device));
  CHECK(other != primary);
  bool rejected = false;
  try {
    reuse();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);
  OK(cuCtxPopCurrent(&popped));
  CHECK(popped == other);
  OK(cuCtxDestroy(other));
  OK(cuDevicePrimaryCtxRelease(device));
  reuse();

  // Native capture may consume warmed slices but never untouched capacity.
  pool.begin_pin_mode();
  OK(r::StreamBeginCapture(pool.stream(),
                           r::StreamCaptureMode::kStreamCaptureModeRelaxed));
  auto* warm = pool.allocate(4096);
  bool reclaimed = false;
  bool missed = false;
  try {
    pool.allocate_on_stream(4096, pool.stream(), [&] { reclaimed = true; });
  } catch (const std::runtime_error&) {
    missed = true;
  }
  CHECK(missed && !reclaimed);
  OK(r::MemsetAsync(warm, 42, 4096, pool.stream()));
  pool.deallocate(warm);
  r::Graph graph{};
  OK(r::StreamEndCapture(pool.stream(), &graph));
  auto lease = pool.commit_pin_mode();
  r::GraphExec exec{};
  OK(r::GraphInstantiate(&exec, graph));
  OK(r::GraphLaunch(exec, pool.stream()));
  OK(r::StreamSynchronize(pool.stream()));
  unsigned char value = 0;
  OK(r::Memcpy(&value, warm, 1, r::kMemcpyDeviceToHost));
  CHECK(value == 42);
  OK(r::GraphExecDestroy(exec));
  OK(r::GraphDestroy(graph));
  lease.reset();
  CHECK(arena.stats().active_allocations == 0);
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
    // Final cleanup must record the tail in the pool's own context and
    // leave the worker's original context on top of the driver stack.
    std::shared_ptr<std::byte> allocation;
    {
      infini::rt::MultiStreamMemoryPool pool(
          infini::rt::Device(infini::rt::Device::Type::kHygon, 0),
          {infini::rt::MemoryPoolPolicy::OnDemand});
      allocation = pool.allocate_shared(4096, copy.stream);
      OK(r::MemsetAsync(allocation.get(), 23, 4096, copy.stream));
    }
    std::thread worker([&] {
      infini::rt::set_runtime_device_type(infini::rt::Device::Type::kHygon);
      OK(r::SetDevice(0));
      OK(cuCtxPushCurrent(b));
      allocation.reset();
      CHECK(records == 1 && last_context == a);
      CUcontext previous{};
      OK(cuCtxPopCurrent(&previous));
      CHECK(previous == b);
    });
    worker.join();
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
  OK(r::ReleaseMemoryPool());
  OK(cuCtxDestroy(b));
  OK(cuCtxDestroy(a));
}
}  // namespace

int main() {
  constexpr auto type = infini::rt::Device::Type::kHygon;
  if (int status = infini::rt::test::ProbeDevices(type)) return status;
  infini::rt::set_runtime_device_type(type);
  OK(cuInit(0));
  OK(r::SetDevice(0));
  plugin_boundaries(cudaStreamDefault);
  plugin_boundaries(cudaStreamNonBlocking);
  replay_tail_reuse();
  saved_record();
  retry_primary();
  OK(r::ReleaseMemoryPool());
  owned_stream_context();
  retry_context();
}
