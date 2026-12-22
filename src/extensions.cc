#include <infini/rt.h>

#ifdef WITH_NVIDIA
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace infini::rt::runtime {
#ifdef WITH_NVIDIA
namespace {
// Keep the optional driver dependency out of a mixed CPU/CUDA SDK's
// load-time dependencies. The runtime already initialized it via GetDevice.
template <class Function>
Function driver_function(const char* name) {
#ifdef _WIN32
  const auto module = GetModuleHandleA("nvcuda.dll");
  return module ? reinterpret_cast<Function>(GetProcAddress(module, name))
                : nullptr;
#else
  static void* const module = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  return module ? reinterpret_cast<Function>(dlsym(module, name)) : nullptr;
#endif
}
}  // namespace
#endif
GraphContext CurrentGraphContext(Stream stream) {
  GraphContext result;
  int index = 0;
  result.native_status = GetDevice(&index);
  if (result.native_status) return result;
  result.device = Device(runtime_device_type(), index);
  if (result.device.type() == Device::Type::kCpu)
    result.scope = GraphContext::Scope::Device;
#ifdef WITH_NVIDIA
  if (result.device.type() == Device::Type::kNvidia && stream) {
    CUcontext current = nullptr, owner = nullptr;
    static auto current_context =
        driver_function<decltype(&cuCtxGetCurrent)>("cuCtxGetCurrent");
    static auto stream_context =
        driver_function<decltype(&cuStreamGetCtx)>("cuStreamGetCtx");
    if (!current_context || !stream_context) {
      result.native_status = CUDA_ERROR_NOT_SUPPORTED;
      return result;
    }
    result.native_status = current_context(&current);
    if (!result.native_status)
      result.native_status = stream_context(stream, &owner);
    if (!result.native_status && current && current == owner) {
      result.context = current;
      result.scope = GraphContext::Scope::Native;
    }
  }
#endif
  return result;
}

Error DeviceGetStreamPriorityRange(int* least, int* greatest) {
  if (!least || !greatest) return static_cast<Error>(1);
#ifdef WITH_NVIDIA
  if (runtime_device_type() == Device::Type::kNvidia)
    return cudaDeviceGetStreamPriorityRange(least, greatest);
#endif
  *least = *greatest = 0;
  return kSuccess;
}
Error StreamCreateWithPriority(Stream* out, int priority) {
  if (!out) return static_cast<Error>(1);
  if (!priority) return StreamCreate(out);
#ifdef WITH_NVIDIA
  if (runtime_device_type() == Device::Type::kNvidia) {
    int lo, hi;
    auto e = DeviceGetStreamPriorityRange(&lo, &hi);
    if (e != kSuccess) return e;
    if (priority < hi || priority > lo) return cudaErrorNotSupported;
    Stream s = nullptr;
    e = cudaStreamCreateWithPriority(&s, cudaStreamDefault, priority);
    if (e != kSuccess) return e;
    int actual;
    e = cudaStreamGetPriority(s, &actual);
    if (e != kSuccess || actual != priority) {
      auto cleanup = cudaStreamDestroy(s);
      if (cleanup != kSuccess) return cleanup;
      return e == kSuccess ? cudaErrorNotSupported : e;
    }
    *out = s;
    return kSuccess;
  }
#endif
  return static_cast<Error>(1);
}
#ifdef INFINI_RT_HAS_GRAPH_API
CaptureResult StreamEndCaptureChecked(Stream s) {
  CaptureResult result{kSuccess, nullptr, CaptureState::Unknown};
  if (runtime_device_type() == Device::Type::kCpu) {
    result.status = static_cast<Error>(1);
    return result;
  }
  result.status = StreamEndCapture(s, &result.graph);
  if (result.status == kSuccess) result.state = CaptureState::Detached;
#ifdef WITH_NVIDIA
  else if (runtime_device_type() == Device::Type::kNvidia) {
    cudaStreamCaptureStatus state;
    if (cudaStreamIsCapturing(s, &state) == cudaSuccess)
      result.state = state == cudaStreamCaptureStatusNone
                         ? CaptureState::Detached
                         : CaptureState::Active;
  }
#endif
  return result;
}
#endif
}  // namespace infini::rt::runtime
