// Inject a single OOM into the shared runtime, then retry on real CUDA.
#include <infini/rt/device_guard.h>
#include <infini/rt/reusable_memory_pool.h>

#include <stdexcept>

namespace {
int allocations = 0;
int waits = 0;
bool correct_backend = false;
}  // namespace

namespace infini::rt::runtime {
Error MallocAsync(void** ptr, std::size_t size, Stream stream) {
  if (++allocations == 1) {
    *ptr = nullptr;
    return cudaErrorMemoryAllocation;
  }
  return cudaMallocAsync(ptr, size, stream);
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
  return cudaStreamDestroy(consumer) == cudaSuccess ? 0 : 4;
}
