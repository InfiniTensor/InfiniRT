// Out-of-tree driver. Build against each framework's own SDK independently.
#include <cuda_runtime_api.h>
#include <infini/rt.h>
#include <link.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>
#ifdef BENCH_LM
#include "execution/graph/graph.hpp"
#include "runtime/runtime.hpp"
#else
#include "core/graph.h"
#include "core/infini_runtime.h"
#include "operators/rms_norm.h"
#endif

static void report_runtime() {
  dl_iterate_phdr(
      [](dl_phdr_info* item, size_t, void*) {
        std::string_view path(item->dlpi_name);
        auto name = path.substr(path.rfind('/') + 1);
        if (name == "libinfinirt.so" || name.find("libinfinirt.so.") == 0)
          std::printf("RUNTIME %s\n", item->dlpi_name);
        return 0;
      },
      nullptr);
}

using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) {
  const int count = argc > 1 ? std::atoi(argv[1]) : 1000;
  const auto cold = Clock::now();
#ifdef BENCH_LM
  using namespace infinilm::runtime;
  auto rt = Runtime::create({Device::Type::kNvidia, 0});
  rt->activate();
  constexpr size_t bytes = 1 << 20;
  auto x = rt->allocateMemory(bytes), y = rt->allocateMemory(bytes);
  rt->setDeviceMemory(x->data(), 57, bytes);
  rt->startGraphRecording(true);
  rt->retainGraphMemory(x);
  rt->retainGraphMemory(y);
  for (int i = 0; i < 8; ++i)
    rt->addGraphOperator(
        std::make_shared<infinilm::execution::graph::RecordedCall>(
            [&] { rt->memcpyD2D(y->data(), x->data(), bytes); }, true));
  auto graph = rt->stopGraphRecording();
  auto report = graph->execution_report();
  if (report.device_graph_segments != 1 || report.host_segments)
    throw std::runtime_error("graph fallback");
  auto run = [&] { graph->run(); };
  auto sync = [&] { rt->syncStream(); };
#else
  using namespace infini;
  auto rt = make_ref<InfiniRuntimeObj>("nvidia", 0);
  auto g = make_ref<GraphObj>(rt);
  auto x = g->addTensor({256, 1024}, DataType::Float32);
  auto w = g->addTensor({1024}, DataType::Float32);
  x->setInput();
  w->setWeight();
  auto y = g->addOp<RMSNormObj>(x, w, nullptr)->getOutput();
  y->setOutput();
  g->dataMalloc();
  std::vector<float> values(256 * 1024);
  for (size_t i = 0; i < values.size(); ++i) values[i] = float(i % 8 + 1);
  x->copyin(values);
  w->copyin(std::vector<float>(1024, 1.f));
  auto run = [&] { rt->runWithGraph(g); };
  auto sync = [&] { rt->sync(); };
#endif
  run();
  sync();
  if (count == 0) {
    // Audit in a separate process. Changing input makes missing and stale
    // replays visible even on a graph whose addresses never change.
    for (int round = 1; round <= 16; ++round) {
#ifdef BENCH_LM
      rt->setDeviceMemory(x->data(), round, bytes);
      sync();
      run();
      sync();
      std::vector<unsigned char> result(bytes);
      rt->memcpyD2H(result.data(), y->data(), bytes);
      sync();
      for (auto v : result)
        if (v != round) return 4;
#else
      for (auto& v : values) v = -v;
      x->copyin(values);
      sync();
      run();
      sync();
      if (rt->getGraphCaptureCount() != 1) return 5;
      auto result = y->copyout<float>();
      for (size_t i = 0; i < values.size(); ++i)
        if (!(std::abs(result[i] - values[i] / std::sqrt(25.5f + 1.e-6f)) <
              1.e-5f))
          return 6;
#endif
    }
    report_runtime();
    std::puts("16 changing-input replays passed");
    return 0;
  }
  auto warm = Clock::now();
  for (int i = 0; i < 1000; ++i) run();
  sync();
  size_t free = 0, total = 0;
  if (infini::rt::runtime::MemGetInfo(&free, &total) !=
      infini::rt::runtime::kSuccess)
    return 3;
  const auto begin = Clock::now();
  for (int i = 0; i < count; ++i) run();
  sync();
  const auto end = Clock::now();
#ifdef BENCH_LM
  std::vector<unsigned char> result(bytes);
  rt->memcpyD2H(result.data(), y->data(), bytes);
  sync();
  for (auto b : result)
    if (b != 57) return 4;
#else
  if (rt->getGraphCaptureCount() != 1) return 5;
  auto result = y->copyout<float>();
  for (size_t i = 0; i < values.size(); ++i)
    if (!(std::abs(result[i] - values[i] / std::sqrt(25.5f + 1.e-6f)) < 1.e-5f))
      return 6;
#endif
  int device, driver, runtime;
  char pci[32];
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetPCIBusId(pci, sizeof(pci), device) != cudaSuccess ||
      cudaDriverGetVersion(&driver) != cudaSuccess ||
      cudaRuntimeGetVersion(&runtime) != cudaSuccess)
    throw std::runtime_error("CUDA device metadata unavailable");
  report_runtime();
  std::printf("DEVICE %s %d %d\n", pci, driver, runtime);
  auto us = [](auto t) {
    return std::chrono::duration<double, std::micro>(t).count();
  };
  std::printf("RESULT %.9f %.3f %.3f %zu\n", us(end - begin) / count,
              us(warm - cold), us(begin - warm), total - free);
}
