#ifndef INFINI_RT_ILUVATAR_RUNTIME__H_
#define INFINI_RT_ILUVATAR_RUNTIME__H_

#include <utility>
#include <vector>

// clang-format off
#include <cuda_runtime.h>
// clang-format on

#include "native/cuda/iluvatar/device_.h"
#include "native/cuda/runtime_.h"

namespace infini::rt::runtime {

template <>
struct Runtime<Device::Type::kIluvatar>
    : GraphRuntime<Runtime<Device::Type::kIluvatar>,
                   CudaRuntime<Runtime<Device::Type::kIluvatar>>> {
  using Error = cudaError_t;

  using Stream = cudaStream_t;

  using Graph = cudaGraph_t;

  using GraphExec = cudaGraphExec_t;

  using Event = cudaEvent_t;

  using StreamCaptureMode = cudaStreamCaptureMode;

  static constexpr Device::Type kDeviceType = Device::Type::kIluvatar;

  static constexpr Error kSuccess = cudaSuccess;

  static constexpr Error kEventNotReady = cudaErrorNotReady;

  static constexpr auto SetDevice = cudaSetDevice;

  static constexpr auto GetDevice = cudaGetDevice;

  static constexpr auto GetDeviceCount = cudaGetDeviceCount;

  static constexpr auto DeviceSynchronize = cudaDeviceSynchronize;

  static constexpr auto Malloc = [](auto&&... args) {
    return cudaMalloc(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MallocHost = [](auto&&... args) {
    return cudaMallocHost(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MallocAsync = [](auto&&... args) {
    return cudaMallocAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto Free = cudaFree;

  static constexpr auto FreeHost = [](auto&&... args) {
    return cudaFreeHost(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto FreeAsync = [](auto&&... args) {
    return cudaFreeAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto MemGetInfo = [](auto&&... args) {
    return cudaMemGetInfo(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto Memcpy = cudaMemcpy;

  static constexpr auto MemcpyAsync = cudaMemcpyAsync;

  static constexpr auto kMemcpyHostToHost = cudaMemcpyHostToHost;

  static constexpr auto kMemcpyHostToDevice = cudaMemcpyHostToDevice;

  static constexpr auto kMemcpyDeviceToHost = cudaMemcpyDeviceToHost;

  static constexpr auto kMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;

  static constexpr auto Memset = cudaMemset;

  static constexpr auto MemsetAsync = [](auto&&... args) {
    return cudaMemsetAsync(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamCreate = [](auto&&... args) {
    return cudaStreamCreate(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamDestroy = [](auto&&... args) {
    return cudaStreamDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamSynchronize = [](auto&&... args) {
    return cudaStreamSynchronize(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamWaitEvent = [](auto&&... args) {
    return cudaStreamWaitEvent(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventCreate = [](auto&&... args) {
    return cudaEventCreate(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventCreateWithFlags = [](auto&&... args) {
    return cudaEventCreateWithFlags(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventRecord = [](auto&&... args) {
    return cudaEventRecord(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventQuery = [](auto&&... args) {
    return cudaEventQuery(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventSynchronize = [](auto&&... args) {
    return cudaEventSynchronize(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventDestroy = [](auto&&... args) {
    return cudaEventDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto EventElapsedTime = [](auto&&... args) {
    return cudaEventElapsedTime(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto kStreamCaptureModeGlobal = cudaStreamCaptureModeGlobal;

  static constexpr auto kStreamCaptureModeThreadLocal =
      cudaStreamCaptureModeThreadLocal;

  static constexpr auto kStreamCaptureModeRelaxed =
      cudaStreamCaptureModeRelaxed;

  static constexpr auto StreamBeginCapture = [](auto&&... args) {
    return cudaStreamBeginCapture(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto StreamEndCapture = [](auto&&... args) {
    return cudaStreamEndCapture(std::forward<decltype(args)>(args)...);
  };

  // The SDK owns the dependency list and may invalidate it on the next
  // capture operation. Copy opaque node handles into caller-owned storage.
  static Error StreamGetCaptureDependencies(Stream stream, void** nodes,
                                            std::size_t* count) {
    if (!count) return cudaErrorInvalidValue;
    cudaStreamCaptureStatus status{};
    const cudaGraphNode_t* edges = nullptr;
    std::size_t size = 0;
    auto error = cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr,
                                             &edges, &size);
    if (error != cudaSuccess) return error;
    if (status != cudaStreamCaptureStatusActive) return cudaErrorInvalidValue;
    if (nodes && *count < size) {
      *count = size;
      return cudaErrorInvalidValue;
    }
    if (nodes)
      for (std::size_t i = 0; i < size; ++i) nodes[i] = edges[i];
    *count = size;
    return cudaSuccess;
  }

  static Error StreamUpdateCaptureDependencies(Stream stream,
                                               void* const* nodes,
                                               std::size_t count,
                                               bool replace) {
    if (!nodes && count) return cudaErrorInvalidValue;
    std::vector<cudaGraphNode_t> edges(count);
    for (std::size_t i = 0; i < count; ++i)
      edges[i] = static_cast<cudaGraphNode_t>(nodes[i]);
    return cudaStreamUpdateCaptureDependencies(
        stream, edges.data(), nullptr, count,
        replace ? cudaStreamSetCaptureDependencies
                : cudaStreamAddCaptureDependencies);
  }

  static constexpr auto GraphDestroy = [](auto&&... args) {
    return cudaGraphDestroy(std::forward<decltype(args)>(args)...);
  };

  static Error GraphInstantiate(GraphExec* graph_exec, Graph graph) {
    return cudaGraphInstantiate(graph_exec, graph, nullptr, nullptr, 0);
  }

  static constexpr auto GraphExecDestroy = [](auto&&... args) {
    return cudaGraphExecDestroy(std::forward<decltype(args)>(args)...);
  };

  static constexpr auto GraphLaunch = [](auto&&... args) {
    return cudaGraphLaunch(std::forward<decltype(args)>(args)...);
  };
};

static_assert(Runtime<Device::Type::kIluvatar>::Validate());

}  // namespace infini::rt::runtime

#endif
