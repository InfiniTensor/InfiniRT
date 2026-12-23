// Interpose the CNRT device queries used by both the native and dispatch APIs.
// No test allocates from the synthetic pool or requires a particular board.
#include <infini/rt/execution.h>

#include "test_helper.h"

namespace {
namespace rt = infini::rt::runtime;
using Native = rt::Runtime<infini::rt::Device::Type::kCambricon>;
cnrtMemPool_t pool = nullptr;
cnrtRet_t probe_status = Native::kSuccess;
}  // namespace

extern "C" cnrtRet_t cnrtGetDeviceCount(unsigned int* count) {
  *count = 1;
  return Native::kSuccess;
}
extern "C" cnrtRet_t cnrtGetDevice(int* device) {
  *device = 0;
  return Native::kSuccess;
}
extern "C" cnrtRet_t cnrtSetDevice(int device) {
  return device == 0 ? Native::kSuccess : cnrtErrorArgsInvalid;
}
extern "C" cnrtRet_t cnrtDeviceGetQueuePriorityRange(int* least,
                                                     int* greatest) {
  *least = 7;
  *greatest = 0;
  return Native::kSuccess;
}
extern "C" cnrtRet_t cnrtDeviceGetMemPool(cnrtMemPool_t* out, int device) {
  if (device != 0) return cnrtErrorArgsInvalid;
  *out = pool;
  return probe_status;
}

int main() {
  infini::rt::test::TestContext test;
  infini::rt::set_runtime_device_type(Native::kDeviceType);
  auto check = [&](bool expected) {
    auto status = Native::kSuccess;
    test.Expect(Native::SupportsAsyncAllocation(&status) == expected &&
                    status == probe_status,
                "Native pool probe lost the handle state or error.");
    const auto caps = infini::rt::capabilities({Native::kDeviceType, 0});
    test.Expect(caps.device_available && caps.status == probe_status &&
                    caps.async_allocation == expected,
                "Device capabilities lost the pool state or error.");
    test.Expect(rt::GetExtensionCapabilities().async_allocation == expected,
                "Extension flag disagrees with the pool probe.");
  };
  check(false);
  pool = reinterpret_cast<cnrtMemPool_t>(&pool);
  check(true);
  // A stale non-null output must not mask a failed query.
  probe_status = cnrtErrorArgsInvalid;
  check(false);
  return test.ExitCode();
}
