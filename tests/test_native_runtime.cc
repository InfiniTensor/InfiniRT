#include <infini/rt.h>
#include INFINI_RT_TEST_RUNTIME_HEADER

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>

#include "device_probe.h"
#include "runtime_cases.h"

namespace {

using Runtime = infini::rt::runtime::Runtime<INFINI_RT_TEST_DEVICE_TYPE>;

constexpr bool kExpectAsyncMemcpySuccess =
    INFINI_RT_TEST_EXPECT_ASYNC_MEMCPY_SUCCESS != 0;
constexpr bool kSupportsHostMemory = INFINI_RT_TEST_SUPPORTS_HOST_MEMORY != 0;
constexpr bool kSupportsMemGetInfo = INFINI_RT_TEST_SUPPORTS_MEM_GET_INFO != 0;
constexpr bool kSupportsMemsetAsync = INFINI_RT_TEST_SUPPORTS_MEMSET_ASYNC != 0;
constexpr bool kSupportsStreamWaitEvent =
    INFINI_RT_TEST_SUPPORTS_STREAM_WAIT_EVENT != 0;
constexpr bool kSupportsEvent = INFINI_RT_TEST_SUPPORTS_EVENT != 0;
constexpr bool kSupportsEventElapsedTime =
    INFINI_RT_TEST_SUPPORTS_EVENT_ELAPSED_TIME != 0;

void ExpectSuccess(infini::rt::test::TestContext* context,
                   typename Runtime::Error status, const char* message) {
  context->Expect(status == Runtime::kSuccess, message);
}

void ExpectFailure(infini::rt::test::TestContext* context,
                   typename Runtime::Error status, const char* message) {
  context->Expect(status != Runtime::kSuccess, message);
}

int SelectDevice() {
  int count = -1;
  const auto status = Runtime::GetDeviceCount(&count);
  if (int result = infini::rt::test::DeviceProbeResult(
          INFINI_RT_TEST_DEVICE_TYPE, status, Runtime::kSuccess, count))
    return result;
  if (Runtime::SetDevice(0) == Runtime::kSuccess) return 0;
  std::cerr << INFINI_RT_TEST_BACKEND_NAME " device selection failed.\n";
  return 1;
}

bool CreateStream(infini::rt::test::TestContext* context,
                  typename Runtime::Stream* stream) {
  const auto status = Runtime::StreamCreate(stream);
  ExpectSuccess(context, status,
                INFINI_RT_TEST_BACKEND_NAME " runtime should create a stream.");
  return status == Runtime::kSuccess;
}

void DestroyStream(infini::rt::test::TestContext* context,
                   typename Runtime::Stream stream) {
  ExpectSuccess(context, Runtime::StreamDestroy(stream),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should destroy a stream.");
}

void TestDevice(infini::rt::test::TestContext* context) {
  int current_device = -1;
  ExpectSuccess(context, Runtime::GetDevice(&current_device),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should get the current device.");
  context->ExpectEqual(current_device, 0,
                       INFINI_RT_TEST_BACKEND_NAME
                       " runtime should keep the current device.");

  int device_count = 0;
  ExpectSuccess(context, Runtime::GetDeviceCount(&device_count),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should get the device count.");
  context->Expect(device_count > 0, INFINI_RT_TEST_BACKEND_NAME
                  " runtime should report at least one device.");
}

void TestMallocAndFree(infini::rt::test::TestContext* context) {
  void* ptr = nullptr;
  ExpectSuccess(context, Runtime::Malloc(&ptr, 16),
                INFINI_RT_TEST_BACKEND_NAME " runtime should allocate memory.");
  context->Expect(ptr != nullptr, INFINI_RT_TEST_BACKEND_NAME
                  " runtime allocation should produce a pointer.");
  if (ptr != nullptr) {
    ExpectSuccess(context, Runtime::Free(ptr),
                  INFINI_RT_TEST_BACKEND_NAME " runtime should free memory.");
  }
}

void TestAsyncMemory(infini::rt::test::TestContext* context) {
#ifdef INFINI_RT_TEST_PROBE_ASYNC_MEMORY
  auto status = Runtime::kSuccess;
  bool supported = Runtime::SupportsAsyncAllocation(&status);
#ifdef INFINI_RT_TEST_MACA_FALLBACK
  supported |= Runtime::UseSynchronousAllocation();
#endif
  if (!context->Expect(status == Runtime::kSuccess,
                       "Failed to probe the device memory pool."))
    return;
#else
  constexpr bool supported = INFINI_RT_TEST_SUPPORTS_ASYNC_MEMORY != 0;
#endif
  infini::rt::test::RuntimeCases<Runtime>{*context, INFINI_RT_TEST_BACKEND_NAME}
      .async_memory(supported);
}

void TestMemcpyRoundTrip(infini::rt::test::TestContext* context) {
  std::array<std::uint8_t, 8> input{0, 1, 2, 3, 4, 5, 6, 7};
  std::array<std::uint8_t, 8> output{};
  void* ptr = nullptr;

  ExpectSuccess(context, Runtime::Malloc(&ptr, input.size()),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should allocate copy memory.");
  if (ptr == nullptr) {
    return;
  }

  ExpectSuccess(context,
                Runtime::Memcpy(ptr, input.data(), input.size(),
                                Runtime::kMemcpyHostToDevice),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should copy host data to runtime memory.");
  ExpectSuccess(context,
                Runtime::Memcpy(output.data(), ptr, output.size(),
                                Runtime::kMemcpyDeviceToHost),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should copy runtime memory to host.");
  ExpectSuccess(context, Runtime::Free(ptr),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should free copy memory.");

  context->ExpectEqual(output, input,
                       INFINI_RT_TEST_BACKEND_NAME
                       " runtime should preserve copied bytes.");
}

void TestMemcpyAsync(infini::rt::test::TestContext* context) {
  std::array<std::uint8_t, 4> input{8, 9, 10, 11};
  std::array<std::uint8_t, 4> output{};
  void* ptr = nullptr;

  ExpectSuccess(context, Runtime::Malloc(&ptr, input.size()),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should allocate async copy memory.");
  if (ptr == nullptr) {
    return;
  }

  typename Runtime::Stream stream{};
  const auto async_status = Runtime::MemcpyAsync(
      ptr, input.data(), input.size(), Runtime::kMemcpyHostToDevice, stream);

  if constexpr (kExpectAsyncMemcpySuccess) {
    ExpectSuccess(context, async_status,
                  INFINI_RT_TEST_BACKEND_NAME
                  " runtime should support async host-to-device copy.");
    ExpectSuccess(context, Runtime::DeviceSynchronize(),
                  INFINI_RT_TEST_BACKEND_NAME
                  " runtime should synchronize async host-to-device copy.");
    ExpectSuccess(context,
                  Runtime::Memcpy(output.data(), ptr, output.size(),
                                  Runtime::kMemcpyDeviceToHost),
                  INFINI_RT_TEST_BACKEND_NAME
                  " runtime should copy async data back to host.");
    context->ExpectEqual(output, input,
                         INFINI_RT_TEST_BACKEND_NAME
                         " runtime should preserve async copied bytes.");
  } else {
    ExpectFailure(context, async_status,
                  INFINI_RT_TEST_BACKEND_NAME
                  " runtime should not report async memcpy success.");
  }

  ExpectSuccess(context, Runtime::Free(ptr),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should free async copy memory.");
}

void TestMemset(infini::rt::test::TestContext* context) {
  std::array<std::uint8_t, 4> output{};
  void* ptr = nullptr;

  ExpectSuccess(context, Runtime::Malloc(&ptr, output.size()),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should allocate memset memory.");
  if (ptr == nullptr) {
    return;
  }

  ExpectSuccess(context, Runtime::Memset(ptr, 0x5A, output.size()),
                INFINI_RT_TEST_BACKEND_NAME " runtime should fill memory.");
  ExpectSuccess(context,
                Runtime::Memcpy(output.data(), ptr, output.size(),
                                Runtime::kMemcpyDeviceToHost),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should copy filled memory to host.");
  ExpectSuccess(context, Runtime::Free(ptr),
                INFINI_RT_TEST_BACKEND_NAME
                " runtime should free memset memory.");

  for (const auto value : output) {
    context->ExpectEqual(value, static_cast<std::uint8_t>(0x5A),
                         INFINI_RT_TEST_BACKEND_NAME
                         " runtime should preserve filled bytes.");
  }
}

template <typename DeviceRuntime>
void TestEventStatus(infini::rt::test::TestContext* context) {
  infini::rt::set_runtime_device_type(INFINI_RT_TEST_DEVICE_TYPE);
  context->Expect(
      !infini::rt::runtime::IsEventNotReady(infini::rt::runtime::kSuccess),
      "Success must not be classified as an incomplete event.");
  if constexpr (kSupportsEvent &&
                INFINI_RT_TEST_DEVICE_TYPE != infini::rt::Device::Type::kCpu) {
    context->Expect(infini::rt::runtime::IsEventNotReady(
                        static_cast<infini::rt::runtime::Error>(
                            DeviceRuntime::kEventNotReady)),
                    "Dispatch must recognize this backend's not-ready status.");
  }
}

void TestEventElapsedTime(infini::rt::test::TestContext* context) {
  const infini::rt::test::RuntimeCases<Runtime> api{
      *context, INFINI_RT_TEST_BACKEND_NAME};
  [[maybe_unused]] float ms =
      api.elapsed_time(kSupportsEvent, kSupportsEventElapsedTime, [&] {
#ifdef WITH_ASCEND
        if constexpr (INFINI_RT_TEST_DEVICE_TYPE ==
                      infini::rt::Device::Type::kAscend) {
          void* scratch = nullptr;
          constexpr std::size_t size = 1 << 20;
          ExpectSuccess(context, Runtime::Malloc(&scratch, size),
                        "Allocate timing scratch.");
          if (scratch) {
            for (int i = 0; i < 8; ++i)
              ExpectSuccess(context,
                            Runtime::MemsetAsync(scratch, i, size,
                                                 typename Runtime::Stream{}),
                            "Enqueue timed memset.");
            ExpectSuccess(
                context, Runtime::StreamSynchronize(typename Runtime::Stream{}),
                "Finish timed writes.");
            ExpectSuccess(context, Runtime::Free(scratch),
                          "Release timing scratch.");
          }
        }
#endif
      });
#ifdef WITH_ASCEND
  if constexpr (INFINI_RT_TEST_DEVICE_TYPE == infini::rt::Device::Type::kAscend)
    context->Expect(ms > 0,
                    "Ascend timing events must report positive elapsed time.");
#endif
}

#ifdef WITH_METAX
void TestMetaXAllocationRecovery(infini::rt::test::TestContext* context) {
  if (INFINI_RT_TEST_DEVICE_TYPE != infini::rt::Device::Type::kMetax) return;
  using MetaX = infini::rt::runtime::Runtime<infini::rt::Device::Type::kMetax>;
  std::size_t free = 0, total = 0;
  if (!context->Expect(
          MetaX::MemGetInfo(&free, &total) == mcSuccess && total > 0,
          "MetaX must report total device memory."))
    return;

  // A handled synchronous error must not veto the next allocation.
  int count = 0;
  if (!context->Expect(MetaX::GetDeviceCount(&count) == mcSuccess &&
                           MetaX::SetDevice(count) != mcSuccess,
                       "An invalid device must fail."))
    return;
  context->Expect(mcPeekAtLastError() != mcSuccess,
                  "The device error must still be pending.");
  void* fresh = nullptr;
  if (context->Expect(MetaX::Malloc(&fresh, 4096) == mcSuccess && fresh,
                      "A handled error must not block MetaX allocation.")) {
    context->ExpectEqual(MetaX::Free(fresh), mcSuccess,
                         "The fresh allocation must be freed.");
  }
  (void)mcGetLastError();

  // A request beyond device capacity exercises OOM without consuming memory.
  void* ptr = nullptr;
  auto status = MetaX::Malloc(&ptr, total + 4096);
  context->ExpectEqual(status, mcErrorMemoryAllocation,
                       "MetaX must report a recoverable allocation error.");
  context->ExpectEqual(
      mcPeekAtLastError(), status,
      "The caller must be able to inspect the allocation failure.");
  if (ptr) MetaX::Free(ptr);

  ptr = nullptr;
  if (context->Expect(MetaX::Malloc(&ptr, 4096) == mcSuccess && ptr,
                      "A small allocation must succeed after the OOM.")) {
    context->ExpectEqual(MetaX::Memset(ptr, 0, 4096), mcSuccess,
                         "A device operation must succeed after the OOM.");
    context->ExpectEqual(MetaX::Free(ptr), mcSuccess,
                         "The recovery allocation must be freed.");
  }
  context->ExpectEqual(mcGetLastError(), status,
                       "Recovery must preserve the pending allocation error.");
  context->ExpectEqual(mcPeekAtLastError(), mcSuccess,
                       "Reading the error must clear it.");
}
#endif

}  // namespace

int main() {
  infini::rt::test::TestContext context;

  if (int status = SelectDevice()) return status;

  TestDevice(&context);
#ifdef WITH_METAX
  TestMetaXAllocationRecovery(&context);
#endif
  TestMallocAndFree(&context);
  const infini::rt::test::RuntimeCases<Runtime> api{
      context, INFINI_RT_TEST_BACKEND_NAME};
  api.host_memory(kSupportsHostMemory);
  TestAsyncMemory(&context);
  api.memory_info(kSupportsMemGetInfo);
  TestMemcpyRoundTrip(&context);
  TestMemcpyAsync(&context);
  TestMemset(&context);
  api.memset_async(kSupportsMemsetAsync);
  api.stream();
  api.event(kSupportsEvent);
  TestEventStatus<Runtime>(&context);
  api.wait_event(kSupportsEvent, kSupportsStreamWaitEvent);
  TestEventElapsedTime(&context);

  return context.ExitCode();
}
