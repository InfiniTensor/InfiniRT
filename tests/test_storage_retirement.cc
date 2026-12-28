// Exercise the real allocator and queue. Override only the SDK boundaries
// whose side effects cannot be inferred from expiring a shared_ptr.
#include <infini/rt/device_guard.h>
#include <infini/rt/multistream_memory_pool.h>

#ifdef INFINI_RT_TEST_CUDA_DRIVER
#include <cuda.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "../src/capture_scope.h"
#include "device_probe.h"

namespace {
using namespace infini::rt;
namespace r = infini::rt::runtime;

void check(bool ok, int line) {
  if (ok) return;
  std::fprintf(stderr, "storage retirement check failed at line %d\n", line);
  std::abort();
}
#define CHECK(expr) check((expr), __LINE__)

int frees = 0;
bool ambiguous = false;
const void* watched = nullptr;
#ifdef WITH_CPU
bool fail_selection = false;
#endif
#ifdef WITH_NVIDIA
int failures = 0, fences = 0;
int sync_failure = 0, event_failures = 0, native_frees = 0;
#ifdef INFINI_RT_TEST_CUDA_DRIVER
int context_queries = 0, context_failure = 0;
#endif
bool unknown_end = false;
#endif
}  // namespace

namespace infini::rt::runtime {
#ifdef WITH_CPU
Error GetDevice(int* index) {
  if (runtime_device_type() != Device::Type::kCpu)
    return generated_detail::DefaultErrorRuntime::GetDevice(index);
  if (fail_selection) return static_cast<Error>(1);
  *index = 0;
  return kSuccess;
}

// Inject failure at the device selection used by temporary resource guards.
Error generated_detail::NativeSetDevice(int index) {
  if (runtime_device_type() != Device::Type::kCpu)
    return generated_detail::DefaultErrorRuntime::SetDevice(index);
  return std::exchange(fail_selection, false) ? static_cast<Error>(1)
                                              : kSuccess;
}
#endif

Error NativeFree(void* ptr) {
  const bool tracked = ptr == watched;
  if (tracked) {
    CHECK(!detail::managed_capture_active());
    ++frees;
  }
#ifdef WITH_NVIDIA
  if (runtime_device_type() == Device::Type::kNvidia) {
    ++native_frees;
    CHECK(cudaFree(ptr) == cudaSuccess);
  } else
#endif
    std::free(ptr);  // CPU Runtime::Malloc uses malloc.
  return tracked && ambiguous ? static_cast<Error>(1) : kSuccess;
}

#ifdef WITH_NVIDIA
#ifdef INFINI_RT_TEST_CUDA_DRIVER
GraphContext AllocationContext(Device d) noexcept {
  GraphContext result;
  result.device = d;
  if (d.type() == Device::Type::kCpu) {
    result.scope = GraphContext::Scope::Device;
    return result;
  }
  ++context_queries;
  if (context_failure && !--context_failure) {
    result.native_status = CUDA_ERROR_INVALID_CONTEXT;
    return result;
  }
  CUcontext current{};
  result.native_status = cuCtxGetCurrent(&current);
  result.context = current;
  if (current) result.scope = GraphContext::Scope::Native;
  return result;
}
#endif

Error NativeFreeAsync(void* ptr, Stream stream) {
  ++native_frees;
  return cudaFreeAsync(ptr, stream);
}

Error StreamSynchronize(Stream stream) {
  if (runtime_device_type() == Device::Type::kCpu) return kSuccess;
  if (sync_failure && !--sync_failure) return cudaErrorInvalidResourceHandle;
  return cudaStreamSynchronize(stream);
}

Error EventSynchronize(Event event) {
  if (runtime_device_type() == Device::Type::kCpu) return kSuccess;
  if (event_failures) {
    --event_failures;
    return cudaErrorInvalidResourceHandle;
  }
  return cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event));
}

Error DeviceSynchronize() {
  CHECK(!detail::managed_capture_active());
  ++fences;
  if (failures) {
    --failures;
    return cudaErrorUnknown;
  }
  return cudaDeviceSynchronize();
}

CaptureResult StreamEndCaptureChecked(Stream s) {
  CaptureResult end{};
  CHECK(StreamEndCapture(s, &end.graph) == kSuccess);
  end.state = unknown_end ? CaptureState::Unknown : CaptureState::Detached;
  return end;
}
#endif
}  // namespace infini::rt::runtime

namespace {
void watch(const std::shared_ptr<void>& owner) {
  watched = owner.get();
  frees = 0;
}

void ambiguous_free(Device d) {
  auto owner = Storage::allocate(d, 32).retain();
  watch(owner);
  ambiguous = true;
  owner.reset();
  CHECK(r::ReleaseMemoryPool() == r::kSuccess);
  CHECK(frees == 1);
  ambiguous = false;
  watched = nullptr;
}

#ifdef WITH_CPU
void host() {
  Device d(Device::Type::kCpu, 0);
  DeviceGuard guard(d.type(), 0, true);
  CompletionQueue q({d, nullptr, 1});
  for (bool rejected : {false, true}) {
    detail::CaptureRetirements retired;
    auto owner = Storage::allocate(d, 32).retain();
    watch(owner);
    Resources incoming;
    bool released = false;
    {
      detail::CaptureScope scope(retired);
      if (rejected) {
        incoming.hold(std::move(owner));
        incoming.hold(std::shared_ptr<void>(nullptr, [&](void*) {
          CHECK(!detail::managed_capture_active());
          released = true;
        }));
        try {
          q.submit(std::move(incoming), [] { CHECK(false); });
          CHECK(false);
        } catch (const std::logic_error&) {
        }
      } else {
        owner.reset();
      }
      CHECK(!frees && !released);
    }
    // Draining a queue cannot stand in for capture detachment.
    q.drain();
    CHECK(!frees && !released);
    retired.release();
    CHECK(frees == 1 && released == rejected);
    watched = nullptr;
  }
  // Failure to select the owner device precedes dispatch. Ownership must
  // survive, even if the last reference disappeared outside a queue.
  auto owner = Storage::allocate(d, 32).retain();
  watch(owner);
  fail_selection = true;
  owner.reset();
  CHECK(!fail_selection && !frees);
  q.drain();
  void* p = nullptr;
  CHECK(r::Malloc(&p, 32) == r::kSuccess && !frees);
  CHECK(r::Free(p) == r::kSuccess && !frees);
  CHECK(r::ReleaseMemoryPool() == r::kSuccess && frees == 1);
  q.drain();
  CHECK(frees == 1);
  ambiguous_free(d);
}
#endif

#ifdef WITH_NVIDIA
constexpr std::size_t bytes = 1u << 20;
enum class Exit { Normal, Rejected, Throw, Unknown };

#ifdef INFINI_RT_TEST_CUDA_DRIVER
void retry_context(Device d, bool direct) {
  // Target the last Direct query, after any diagnostic allocation probes.
  // Pooled storage inherits its client's validated identity.
  if (direct) {
    context_queries = 0;
    auto probe = Storage::allocate(d, bytes).retain();
    const int queries = context_queries;
    probe.reset();
    CHECK(queries >= 2);
    context_failure = queries;
  }
  auto owner = Storage::allocate(d, bytes).retain();
  CHECK(!context_failure);
  const auto before = native_frees;
  if (!direct) context_failure = 1;
  owner.reset();
  CHECK(!context_failure);
  CHECK(r::ReleaseMemoryPool() == r::kSuccess);
  CHECK(native_frees == before + 1);
  CHECK(r::ReleaseMemoryPool() == r::kSuccess && native_frees == before + 1);
}
#endif

void retry_close(ExecutionContext ctx, bool arena) {
  const bool async = r::GetExtensionCapabilities().async_allocation;
  for (bool submitted : {false, true}) {
    if (submitted && arena && !async) continue;
    void* ptr = nullptr;
    CHECK(r::MallocAsync(&ptr, bytes, ctx.stream) == r::kSuccess && ptr);
    CHECK(r::FreeAsync(ptr, ctx.stream) == r::kSuccess);
    const int before = native_frees;
    // Fail before and after native free submission. Replay a failed
    // checkpoint or confirmation fence, never the free itself.
    for (int attempt = 0; attempt != 2; ++attempt) {
      if (!submitted && !arena)
        event_failures = 1;
      else
        sync_failure = submitted && arena && !attempt ? 2 : 1;
      CHECK(r::ReleaseMemoryPool() == cudaErrorInvalidResourceHandle);
      CHECK(!sync_failure && !event_failures);
      CHECK(native_frees == before + int(submitted));
#ifdef INFINI_RT_TEST_CUDA_DRIVER
      if (!submitted && !attempt) {
        CUcontext original{}, other{};
        CHECK(cuCtxGetCurrent(&original) == CUDA_SUCCESS && original);
        CHECK(cuCtxCreate(&other, 0, ctx.device.index()) == CUDA_SUCCESS);
        CHECK(r::ReleaseMemoryPool() == r::kSuccess && native_frees == before);
        CHECK(cuCtxDestroy(other) == CUDA_SUCCESS);
        CHECK(cuCtxSetCurrent(original) == CUDA_SUCCESS);
      }
#endif
    }
    CHECK(r::ReleaseMemoryPool() == r::kSuccess && native_frees == before + 1);
    CHECK(r::ReleaseMemoryPool() == r::kSuccess && native_frees == before + 1);
  }
}

void capture(ExecutionContext ctx, bool direct, Exit path) {
  CompletionQueue q(ctx);
  Resources incoming;
  auto owner = Storage::allocate(ctx.device, bytes).retain();
  watch(owner);
  auto before = fences;
  if (path == Exit::Rejected) incoming.hold(std::move(owner));
  unknown_end = path == Exit::Unknown;
  try {
    auto graph = CapturedGraph::capture(ctx, {}, [&] {
      if (path == Exit::Rejected)
        q.submit(std::move(incoming), [] { CHECK(false); });
      owner.reset();
      CHECK(frees == 0 && before == fences);
      if (path == Exit::Throw) throw std::runtime_error("cancel");
    });
    CHECK(path == Exit::Normal);
  } catch (const std::exception&) {
    CHECK(path != Exit::Normal);
  }
  q.drain();
  if (unknown_end) {
    CHECK((r::ReleaseMemoryPool() == r::kSuccess) == direct);
    CHECK(frees == 0 && before == fences);
  } else {
    CHECK(direct ? frees == 1 : fences == before + 1);
    watched = nullptr;
    void* p = nullptr;
    CHECK(r::Malloc(&p, bytes) == r::kSuccess);
    CHECK(r::Free(p) == r::kSuccess);
    CHECK(r::ReleaseMemoryPool() == r::kSuccess);
  }
}

void retry(ExecutionContext ctx) {
  CompletionQueue q(ctx);
  {
    auto storage = Storage::allocate(ctx.device, bytes / 2).retain();
    const int initial = fences;
    failures = 1;
    storage.reset();
    CHECK(fences == initial + 1);
    q.drain();
    CHECK(fences == initial + 1);
    void *live = nullptr, *reused = nullptr;
    CHECK(r::Malloc(&live, bytes / 2) == r::kSuccess);
    CHECK(fences == initial + 1);
    // The live pointer prevents close, but the orphan has been returned.
    CHECK(r::ReleaseMemoryPool() != r::kSuccess);
    CHECK(fences == initial + 2);
    CHECK(r::Malloc(&reused, bytes / 2) == r::kSuccess);
    CHECK(r::Free(reused) == r::kSuccess);
    CHECK(r::Free(live) == r::kSuccess);
    CHECK(r::ReleaseMemoryPool() == r::kSuccess);
  }
  {
    auto storage = Storage::allocate(ctx.device, bytes).retain();
    const int initial = fences;
    failures = 2;
    storage.reset();
    CHECK(r::ReleaseMemoryPool() == cudaErrorUnknown);
    CHECK(fences == initial + 2);
    CHECK(r::ReleaseMemoryPool() == r::kSuccess);
    CHECK(fences == initial + 3);
    void* full = nullptr;
    CHECK(r::Malloc(&full, bytes) == r::kSuccess);
    CHECK(r::Free(full) == r::kSuccess);
    CHECK(r::ReleaseMemoryPool() == r::kSuccess);
  }
#ifdef INFINI_RT_TEST_CUDA_DRIVER
  // The deleter must bind the original allocation context, then restore
  // the user's second context. A close there cannot consume our retry.
  auto owner = Storage::allocate(ctx.device, bytes).retain();
  CUcontext original{}, other{}, current{};
  CHECK(cuCtxGetCurrent(&original) == CUDA_SUCCESS && original);
  CHECK(cuCtxCreate(&other, 0, ctx.device.index()) == CUDA_SUCCESS);
  failures = 1;
  const int before = fences;
  owner.reset();
  CHECK(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == other);
  CHECK(r::ReleaseMemoryPool() == r::kSuccess && fences == before + 1);
  CHECK(cuCtxDestroy(other) == CUDA_SUCCESS);
  CHECK(cuCtxSetCurrent(original) == CUDA_SUCCESS);
  CHECK(r::ReleaseMemoryPool() == r::kSuccess && fences == before + 2);
#endif
}
#endif
}  // namespace

int main(int argc, char** argv) {
#ifdef WITH_CPU
  if (test::RunHostTests(argc, argv)) {
    host();
    return 0;
  }
#endif
#ifdef WITH_NVIDIA
  CHECK(argc == 2);
  constexpr auto gpu = Device::Type::kNvidia;
  if (auto result = test::ProbeDevices(gpu)) return result;
  DeviceGuard guard(gpu, 0, true);
  ExecutionContext ctx{Device(gpu), nullptr, 1};
  CHECK(r::StreamCreate(&ctx.stream) == r::kSuccess);
  const bool direct = std::strcmp(argv[1], "direct") == 0;
#ifdef INFINI_RT_TEST_CUDA_DRIVER
  retry_context(ctx.device, direct);
#endif
  if (!direct) retry_close(ctx, std::strcmp(argv[1], "arena") == 0);
  if (direct)
    ambiguous_free(ctx.device);
  else
    retry(ctx);
  // Unknown is terminal. The test driver detached the stream but withheld
  // confirmation, so the graph must remain isolated until process exit.
  for (auto path : {Exit::Normal, Exit::Rejected, Exit::Throw, Exit::Unknown})
    capture(ctx, direct, path);
  CHECK(r::StreamDestroy(ctx.stream) == r::kSuccess);
#endif
}
