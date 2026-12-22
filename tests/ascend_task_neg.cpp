// One 910B vector block for the graph task update regression.
#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void task_neg(GM_ADDR src, GM_ADDR dst) {
  constexpr int n = 4096;
  GlobalTensor<float> a, b;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src), n);
  b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst), n);
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> input;
  TQue<QuePosition::VECOUT, 1> output;
  pipe.InitBuffer(input, 1, n * sizeof(float));
  pipe.InitBuffer(output, 1, n * sizeof(float));
  auto x = input.AllocTensor<float>();
  DataCopy(x, a, n);
  input.EnQue(x);
  x = input.DeQue<float>();
  auto y = output.AllocTensor<float>();
  Muls(y, x, -1.f, n);
  output.EnQue(y);
  input.FreeTensor(x);
  y = output.DeQue<float>();
  DataCopy(b, y, n);
  output.FreeTensor(y);
}

extern "C" void submit_test_neg(void* stream, void* src, void* dst) {
  task_neg<<<1, nullptr, stream>>>(static_cast<unsigned char*>(src),
                                   static_cast<unsigned char*>(dst));
}
