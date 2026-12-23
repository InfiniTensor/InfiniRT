#include <infini/rt.h>

// Exercise the installed backend specialization from a DSO that exports
// only its two entry points. Inline storage cannot be shared by accident.
using Native = infini::rt::runtime::Runtime<infini::rt::Device::Type::kHygon>;

extern "C" __attribute__((visibility("default"))) cudaError_t
plugin_launch(cudaGraphExec_t exec, cudaStream_t stream) {
  return Native::GraphLaunch(exec, stream);
}

extern "C" __attribute__((visibility("default"))) cudaError_t
plugin_sync(cudaStream_t stream) {
  return Native::StreamSynchronize(stream);
}
