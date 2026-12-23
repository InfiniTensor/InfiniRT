// Inject a single OOM into the shared runtime, then retry on real CUDA.
#include <infini/rt/device_guard.h>
#include <infini/rt/reusable_memory_pool.h>

#include <stdexcept>

namespace {
int allocations = 0;
int waits = 0;
bool correct_backend = false;
bool inject = false, fail_get = false, fail_set = false;
int frees = 0;
}  // namespace

namespace infini::rt::runtime {
Error GetDevice(int* index) {
  if (fail_get) {
    fail_get = false;
    fail_set = true;
    return cudaErrorUnknown;
  }
  if (runtime_device_type() == Device::Type::kCpu) {
    *index = 0;
    return kSuccess;
  }
  return cudaGetDevice(index);
}

Error SetDevice(int index) {
  if (fail_set) {
    fail_set = false;
    return cudaErrorUnknown;
  }
  return runtime_device_type() == Device::Type::kCpu ? kSuccess
                                                     : cudaSetDevice(index);
}

Error StreamQuery(Stream) { return cudaErrorNotReady; }

Error FreeAsync(void* ptr, Stream stream) {
  auto status = cudaFreeAsync(ptr, stream);
  if (status == cudaSuccess) ++frees;
  return status;
}

Error MallocAsync(void** ptr, std::size_t size, Stream stream) {
  if (++allocations == 1) {
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  auto status = cudaMallocAsync(ptr, size, stream);
  fail_get = inject && status == cudaSuccess;
  return status;
}

Error StreamWaitEvent(Stream stream, Event event, unsigned flags) {
  ++waits;
  correct_backend = runtime_device_type() == Device::Type::kNvidia;
  if (!correct_backend) return cudaErrorInvalidDevice;
  return cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(event), flags);
}
}  // namespace infini::rt::runtime

int main() {
  using namespace infini::rt;
  Device gpu{Device::Type::kNvidia, 0};
  DeviceGuard guard(gpu.type(), 0, true);
  ReusableMemoryPool pool(gpu);
  runtime::Stream consumer{};
  if (cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking) !=
      cudaSuccess)
    return 1;
  auto* ptr = pool.allocate_on_stream(
      4096, consumer, [] { set_runtime_device_type(Device::Type::kCpu); });
  if (allocations != 2 || waits != 1 || !correct_backend) return 2;
  if (cudaMemsetAsync(ptr, 1, 4096, consumer) != cudaSuccess ||
      cudaStreamSynchronize(consumer) != cudaSuccess)
    return 3;
  pool.deallocate(ptr);
  pool.trim();
  if (frees != 1) return 5;
  // Fail device selection after allocation, before the readiness event.
  inject = true;
  try {
    (void)pool.allocate_on_stream(4096, consumer);
    return 6;
  } catch (const std::runtime_error&) {
  }
  inject = false;
  if (allocations != 3 || fail_get || fail_set) return 7;
  pool.trim();
  if (frees != 2) return 8;
  ptr = pool.allocate_on_stream(4096, consumer);
  if (cudaStreamSynchronize(consumer) != cudaSuccess) return 9;
  pool.deallocate(ptr);
  pool.trim();
  if (allocations != 4 || frees != 3) return 10;
  return cudaStreamDestroy(consumer) == cudaSuccess ? 0 : 4;
}
