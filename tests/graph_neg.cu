#include <cuda_runtime.h>

namespace {
__global__ void negate(const float* in, float* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = -in[i];
}
}  // namespace
extern "C" int launch_graph_neg(void* stream, const float* in, float* out,
                                int n) {
  negate<<<n / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(in, out);
  return static_cast<int>(cudaGetLastError());
}
