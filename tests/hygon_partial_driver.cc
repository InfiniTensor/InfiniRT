#include <cuda.h>
#include <dlfcn.h>

// Expose every queried symbol except cuDevicePrimaryCtxRetain. Linking
// directly to the driver would also expose the omitted symbol via dlsym.
#define FORWARD(name, args, call)                                      \
  extern "C" CUresult name args {                                      \
    static auto fn =                                                   \
        reinterpret_cast<decltype(&name)>(dlsym(RTLD_DEFAULT, #name)); \
    return fn ? fn call : CUDA_ERROR_NOT_SUPPORTED;                    \
  }

FORWARD(cuCtxGetCurrent, (CUcontext * context), (context))
FORWARD(cuCtxPushCurrent_v2, (CUcontext context), (context))
FORWARD(cuCtxPopCurrent_v2, (CUcontext * context), (context))
FORWARD(cuStreamGetCtx, (CUstream stream, CUcontext* context),
        (stream, context))
FORWARD(cuDeviceGet, (CUdevice * device, int index), (device, index))
FORWARD(cuDevicePrimaryCtxRelease_v2, (CUdevice device), (device))
