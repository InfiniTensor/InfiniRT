#include <infini/rt.h>
#include <infini/rt/execution.h>
#include <infini/rt/memory_pool_types.h>
#include <infini/rt/multistream_memory_pool.h>
#include <infini/rt/reusable_memory_pool.h>
#if defined(INFINI_RT_CONSUMER_BACKEND_HYGON)
#include <infini/rt/hygon/driver_.h>
#include <infini/rt/hygon/runtime_.h>
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "device_probe.h"

int main() {
  static_assert(std::is_same_v<
                decltype(infini::rt::MemoryPoolOptions{}.policy),
                infini::rt::MemoryPoolPolicy>);
  if (infini::rt::PoolFreeDiagnostics{}.ambiguous_blocks) return 1;
  infini::rt::Completion empty;
  if (empty.valid()) return 1;
  try {
    (void)empty.query();
    return 1;
  } catch (const std::logic_error&) {
  }

  std::vector<float> data{1.0f, 2.0f, 3.0f, 4.0f};
  const infini::rt::Device device{infini::rt::Device::Type::kCpu};
  const std::vector<std::size_t> shape{2, 2};
  const std::vector<std::ptrdiff_t> default_strides{2, 1};
  const std::vector<std::ptrdiff_t> explicit_strides{1, 2};
  const infini::rt::TensorView::Strides filled_strides(shape.size(), 0);
  const infini::rt::TensorView default_view{
      data.data(), shape, infini::rt::DataType::kFloat32, device};
  const infini::rt::TensorView explicit_view{data.data(), shape,
                                             infini::rt::DataType::kFloat32,
                                             device, explicit_strides};

  if (device.ToString() != "cpu:0") {
    return 1;
  }

  if (filled_strides.size() != shape.size() || filled_strides[0] != 0 ||
      filled_strides[1] != 0) {
    return 1;
  }

  if (default_view.numel() != 4 || !default_view.IsContiguous() ||
      default_view.shape() != shape ||
      default_view.strides() != default_strides || default_view.size(-1) != 2 ||
      default_view.stride(-1) != 1) {
    return 1;
  }

  if (explicit_view.numel() != 4 || explicit_view.IsContiguous() ||
      explicit_view.shape() != shape ||
      explicit_view.strides() != explicit_strides ||
      explicit_view.size(0) != 2 || explicit_view.stride(0) != 1) {
    return 1;
  }

#if defined(INFINI_RT_CONSUMER_BACKEND_CPU) ||       \
    defined(INFINI_RT_CONSUMER_BACKEND_NVIDIA) ||    \
    defined(INFINI_RT_CONSUMER_BACKEND_ILUVATAR) ||  \
    defined(INFINI_RT_CONSUMER_BACKEND_HYGON) ||     \
    defined(INFINI_RT_CONSUMER_BACKEND_THEAD) ||     \
    defined(INFINI_RT_CONSUMER_BACKEND_METAX) ||     \
    defined(INFINI_RT_CONSUMER_BACKEND_MARS) ||      \
    defined(INFINI_RT_CONSUMER_BACKEND_MOORE) ||     \
    defined(INFINI_RT_CONSUMER_BACKEND_CAMBRICON) || \
    defined(INFINI_RT_CONSUMER_BACKEND_ASCEND)
  namespace runtime = infini::rt::runtime;
#if defined(INFINI_RT_CONSUMER_BACKEND_CPU)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kCpu;
  constexpr bool kExpectAsyncMemcpySuccess = false;
#elif defined(INFINI_RT_CONSUMER_BACKEND_NVIDIA)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kNvidia;
  constexpr bool kExpectAsyncMemcpySuccess = true;
#elif defined(INFINI_RT_CONSUMER_BACKEND_ILUVATAR)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kIluvatar;
  constexpr bool kExpectAsyncMemcpySuccess = true;
#elif defined(INFINI_RT_CONSUMER_BACKEND_HYGON)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kHygon;
  constexpr bool kExpectAsyncMemcpySuccess = true;
#elif defined(INFINI_RT_CONSUMER_BACKEND_THEAD)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kThead;
  constexpr bool kExpectAsyncMemcpySuccess = true;
#elif defined(INFINI_RT_CONSUMER_BACKEND_METAX)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kMetax;
  constexpr bool kExpectAsyncMemcpySuccess = true;
#elif defined(INFINI_RT_CONSUMER_BACKEND_MARS)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kMars;
  constexpr bool kExpectAsyncMemcpySuccess = true;
#elif defined(INFINI_RT_CONSUMER_BACKEND_MOORE)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kMoore;
  constexpr bool kExpectAsyncMemcpySuccess = true;
#elif defined(INFINI_RT_CONSUMER_BACKEND_CAMBRICON)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kCambricon;
  constexpr bool kExpectAsyncMemcpySuccess = true;
#elif defined(INFINI_RT_CONSUMER_BACKEND_ASCEND)
  constexpr auto kExpectedDeviceType = infini::rt::Device::Type::kAscend;
  constexpr bool kExpectAsyncMemcpySuccess = true;
#endif
  infini::rt::set_runtime_device_type(kExpectedDeviceType);
  if (infini::rt::runtime_device_type() != kExpectedDeviceType) {
    return 1;
  }

  std::array<std::uint8_t, 4> input{1, 2, 3, 4};
  std::array<std::uint8_t, 4> output{};
  void* ptr = nullptr;
  if (int status = infini::rt::test::ProbeDevices(kExpectedDeviceType))
    return status;
  if (runtime::SetDevice(0) != runtime::kSuccess) return 1;
  int current_device = -1;
  if (runtime::GetDevice(&current_device) != runtime::kSuccess) {
    return 1;
  }
  if (current_device != 0) {
    return 1;
  }
  if (runtime::Malloc(&ptr, input.size()) != runtime::kSuccess) {
    return 1;
  }
  if (ptr == nullptr) {
    return 1;
  }
  if (runtime::Memcpy(ptr, input.data(), input.size(),
                      runtime::kMemcpyHostToDevice) != runtime::kSuccess) {
    return 1;
  }
  runtime::Stream stream{};
  const auto async_status = runtime::MemcpyAsync(
      ptr, input.data(), input.size(), runtime::kMemcpyHostToDevice, stream);
  if (kExpectAsyncMemcpySuccess && async_status != runtime::kSuccess) {
    return 1;
  }
  if (!kExpectAsyncMemcpySuccess && async_status == runtime::kSuccess) {
    return 1;
  }
  if (runtime::DeviceSynchronize() != runtime::kSuccess) {
    return 1;
  }
  if (runtime::Memcpy(output.data(), ptr, output.size(),
                      runtime::kMemcpyDeviceToHost) != runtime::kSuccess) {
    return 1;
  }
  if (output != input) {
    return 1;
  }
  if (runtime::Free(ptr) != runtime::kSuccess) {
    return 1;
  }
#endif

#if defined(INFINI_RT_CONSUMER_BACKEND_HYGON)
  // The Hygon driver interface is header-only and its entry points live in
  // the CUDA driver library, not in cudart. Referencing every one of them
  // makes this executable's link fail when the installed InfiniRT target
  // does not carry that dependency - on any machine, with or without a
  // device, which is exactly the stage the missing symbol belongs to.
  namespace hygon_driver = infini::rt::driver;
  using HygonDriver = hygon_driver::Driver<infini::rt::Device::Type::kHygon>;
  using DriverEntryPoint = void (*)();
  // The volatile store keeps each address from being folded away at
  // optimization time.
  volatile DriverEntryPoint driver_entry_point = nullptr;
  using HygonRuntime = runtime::Runtime<infini::rt::Device::Type::kHygon>;
  // Saving EventRecord by value must preserve its single-argument form.
  auto record = HygonRuntime::EventRecord;
  using Event = HygonRuntime::Event;
  static_assert(std::is_invocable_v<decltype(record), Event>);
  static_assert(
      std::is_invocable_v<decltype(record), Event, HygonRuntime::Stream>);
  auto wait = HygonRuntime::StreamWaitEvent;
  Event event{};
  if (HygonRuntime::EventCreate(&event) != HygonRuntime::kSuccess ||
      record(event) != HygonRuntime::kSuccess ||
      HygonRuntime::StreamWaitEvent(nullptr, event) != HygonRuntime::kSuccess ||
      HygonRuntime::StreamWaitEvent(nullptr, event, 0) !=
          HygonRuntime::kSuccess ||
      wait(nullptr, event) != HygonRuntime::kSuccess ||
      wait(nullptr, event, 0) != HygonRuntime::kSuccess ||
      HygonRuntime::EventDestroy(event) != HygonRuntime::kSuccess)
    return 1;
  auto* volatile launch = &HygonRuntime::GraphLaunch;
  if (!launch) return 1;
  driver_entry_point =
      reinterpret_cast<DriverEntryPoint>(HygonDriver::ModuleLoadData);
  driver_entry_point =
      reinterpret_cast<DriverEntryPoint>(HygonDriver::ModuleGetFunction);
  driver_entry_point =
      reinterpret_cast<DriverEntryPoint>(HygonDriver::ModuleUnload);
  driver_entry_point =
      reinterpret_cast<DriverEntryPoint>(HygonDriver::FuncGetAttribute);
  driver_entry_point =
      reinterpret_cast<DriverEntryPoint>(HygonDriver::FuncSetCacheConfig);
  driver_entry_point =
      reinterpret_cast<DriverEntryPoint>(HygonDriver::FuncSetAttribute);
  driver_entry_point =
      reinterpret_cast<DriverEntryPoint>(HygonDriver::LaunchKernel);
  if (driver_entry_point == nullptr) {
    return 1;
  }
#endif

  return 0;
}
