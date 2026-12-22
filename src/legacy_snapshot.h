// Snapshot support and the CCL sampling hook from InfiniCore 1ab85ef.
// Included only by legacy.cc for CUDA-family builds.
#include <chrono>
#include <deque>
#include <mutex>
#include <unordered_map>
#ifndef _WIN32
#include <dlfcn.h>
#endif
// Communication sampling — shared by all CUDA-like backends
// (NVIDIA, Iluvatar, QY, Hygon, Ali, …)
// ============================================================
namespace {

struct PendingCommunicationSample {
  cudaEvent_t start_event = nullptr;
  cudaEvent_t end_event = nullptr;
  uint64_t bytes = 0;
};

struct CompletedCommunicationSample {
  std::chrono::steady_clock::time_point completed_at;
  double duration_ms = 0.0;
  uint64_t bytes = 0;
};

struct DeviceCommunicationState {
  std::deque<PendingCommunicationSample> pending;
  std::deque<CompletedCommunicationSample> recent;
};

struct CommunicationStatsStore {
  std::mutex mutex;
  std::unordered_map<int, DeviceCommunicationState> per_device;
};

CommunicationStatsStore &communicationStatsStore() {
  static CommunicationStatsStore store;
  return store;
}

constexpr auto kCommunicationWindow = std::chrono::seconds(1);

void destroyCommunicationSample(const PendingCommunicationSample &sample) {
  if (sample.start_event != nullptr) {
    cudaEventDestroy(sample.start_event);
  }
  if (sample.end_event != nullptr) {
    cudaEventDestroy(sample.end_event);
  }
}

template <typename DeviceFn>
cudaError_t withDeviceGuard(int device_id, DeviceFn &&fn) {
  int previous_device = 0;
  auto status = cudaGetDevice(&previous_device);
  if (status != cudaSuccess) {
    return status;
  }

  if (previous_device != device_id) {
    status = cudaSetDevice(device_id);
    if (status != cudaSuccess) {
      return status;
    }
  }

  auto fn_status = fn();

  if (previous_device != device_id) {
    auto restore_status = cudaSetDevice(previous_device);
    if (fn_status == cudaSuccess && restore_status != cudaSuccess) {
      fn_status = restore_status;
    }
  }
  return fn_status;
}

void pruneCommunicationWindow(DeviceCommunicationState &state,
                              std::chrono::steady_clock::time_point now) {
  while (!state.recent.empty() &&
         now - state.recent.front().completed_at > kCommunicationWindow) {
    state.recent.pop_front();
  }
}

void flushCompletedCommunicationSamples(int device_id,
                                        DeviceCommunicationState &state) {
  std::deque<PendingCommunicationSample> remaining;

  auto status = withDeviceGuard(device_id, [&]() {
    for (auto &sample : state.pending) {
      auto query_status = cudaEventQuery(sample.end_event);
      if (query_status == cudaSuccess) {
        float elapsed_ms = 0.0f;
        auto elapsed_status = cudaEventElapsedTime(
            &elapsed_ms, sample.start_event, sample.end_event);
        if (elapsed_status == cudaSuccess) {
          state.recent.push_back({std::chrono::steady_clock::now(),
                                  static_cast<double>(elapsed_ms),
                                  sample.bytes});
        }
        destroyCommunicationSample(sample);
      } else if (query_status == cudaErrorNotReady) {
        remaining.push_back(sample);
      } else {
        destroyCommunicationSample(sample);
      }
    }
    return cudaSuccess;
  });

  if (status == cudaSuccess) {
    state.pending.swap(remaining);
  }
}

void populateCommunicationSnapshot(int device_id,
                                   infinirtDeviceResourceSnapshot_t *snapshot) {
  auto &store = communicationStatsStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  auto &state = store.per_device[device_id];

  flushCompletedCommunicationSamples(device_id, state);
  auto now = std::chrono::steady_clock::now();
  pruneCommunicationWindow(state, now);

  double total_comm_ms = 0.0;
  uint64_t total_comm_bytes = 0;
  for (auto const &sample : state.recent) {
    total_comm_ms += sample.duration_ms;
    total_comm_bytes += sample.bytes;
  }

  double window_ms =
      std::chrono::duration<double, std::milli>(kCommunicationWindow).count();

  snapshot->communication_bytes = total_comm_bytes;
  // Avoid std::min — Corex SDK cuda_wrappers/algorithm conflicts with
  // the standard library on float-vs-double template deduction.
  double ratio = total_comm_ms / window_ms;
  snapshot->communication_time_ratio =
      static_cast<float>(ratio > 1.0 ? 1.0 : ratio);
  snapshot->valid_fields |= INFINIRT_RESOURCE_FIELD_COMMUNICATION;
}

}  // namespace

// ============================================================
// GPU utilization via management library (NVML / IXML)
//
// NVIDIA: dlopen libnvidia-ml.so  → nvml* symbols
// Iluvatar: dlopen libixml.so     → same nvml* symbols (IXML is
//           an NVML-compatible management library)
// ============================================================
#if !defined(_WIN32) && (defined(WITH_NVIDIA) || defined(WITH_ILUVATAR))
namespace {

typedef struct nvmlDevice_st *nvmlDevice_t;
typedef int nvmlReturn_t;

struct nvmlUtilization_t {
  unsigned int gpu;
  unsigned int memory;
};

constexpr nvmlReturn_t NVML_SUCCESS = 0;

using NvmlInitV2Fn = nvmlReturn_t (*)();
using NvmlShutdownFn = nvmlReturn_t (*)();
using NvmlDeviceGetHandleByIndexV2Fn = nvmlReturn_t (*)(unsigned int,
                                                        nvmlDevice_t *);
using NvmlDeviceGetUtilizationRatesFn = nvmlReturn_t (*)(nvmlDevice_t,
                                                         nvmlUtilization_t *);

struct NvmlApi {
  void *handle = nullptr;
  NvmlInitV2Fn init_v2 = nullptr;
  NvmlShutdownFn shutdown = nullptr;
  NvmlDeviceGetHandleByIndexV2Fn get_handle_by_index_v2 = nullptr;
  NvmlDeviceGetUtilizationRatesFn get_utilization_rates = nullptr;
  bool available = false;
  bool initialized = false;
};

NvmlApi &nvmlApi() {
  static NvmlApi api = []() {
    NvmlApi loaded;
    const char *candidates[] = {
#if defined(WITH_NVIDIA)
      "libnvidia-ml.so.1",
      "libnvidia-ml.so",
      "libnvidia-ml.dylib",
#elif defined(WITH_ILUVATAR)
      "libixml.so",
#endif
    };

    for (auto candidate : candidates) {
      loaded.handle = dlopen(candidate, RTLD_LAZY | RTLD_LOCAL);
      if (loaded.handle != nullptr) {
        break;
      }
    }

    if (loaded.handle == nullptr) {
      return loaded;
    }

    loaded.init_v2 =
        reinterpret_cast<NvmlInitV2Fn>(dlsym(loaded.handle, "nvmlInit_v2"));
    loaded.shutdown =
        reinterpret_cast<NvmlShutdownFn>(dlsym(loaded.handle, "nvmlShutdown"));
    loaded.get_handle_by_index_v2 =
        reinterpret_cast<NvmlDeviceGetHandleByIndexV2Fn>(
            dlsym(loaded.handle, "nvmlDeviceGetHandleByIndex_v2"));
    loaded.get_utilization_rates =
        reinterpret_cast<NvmlDeviceGetUtilizationRatesFn>(
            dlsym(loaded.handle, "nvmlDeviceGetUtilizationRates"));

    loaded.available = loaded.init_v2 != nullptr &&
                       loaded.shutdown != nullptr &&
                       loaded.get_handle_by_index_v2 != nullptr &&
                       loaded.get_utilization_rates != nullptr;
    return loaded;
  }();
  return api;
}

bool tryPopulateNvmlUtilization(int device_id,
                                infinirtDeviceResourceSnapshot_t *snapshot) {
  auto &api = nvmlApi();
  if (!api.available) {
    return false;
  }

  static std::mutex init_lock;
  std::lock_guard<std::mutex> lock(init_lock);
  if (!api.initialized) {
    if (api.init_v2() != NVML_SUCCESS) {
      return false;
    }
    api.initialized = true;
  }

  nvmlDevice_t device = nullptr;
  if (api.get_handle_by_index_v2(static_cast<unsigned int>(device_id),
                                 &device) != NVML_SUCCESS) {
    return false;
  }

  nvmlUtilization_t util{};
  if (api.get_utilization_rates(device, &util) != NVML_SUCCESS) {
    return false;
  }

  snapshot->compute_utilization = static_cast<float>(util.gpu) / 100.0f;
  snapshot->memory_bandwidth_utilization =
      static_cast<float>(util.memory) / 100.0f;
  snapshot->kernel_time_ratio = snapshot->compute_utilization;
  snapshot->valid_fields |=
      INFINIRT_RESOURCE_FIELD_COMPUTE_UTILIZATION |
      INFINIRT_RESOURCE_FIELD_MEMORY_BANDWIDTH_UTILIZATION |
      INFINIRT_RESOURCE_FIELD_KERNEL_TIME_RATIO;
  snapshot->estimated_fields |= INFINIRT_RESOURCE_FIELD_KERNEL_TIME_RATIO;
  return true;
}

}  // namespace
#endif

#if defined(WITH_NVIDIA)
namespace infinirt::cuda {
#elif defined(WITH_ILUVATAR)
namespace infinirt::iluvatar {
#elif defined(WITH_HYGON)
namespace infinirt::hygon {
#endif

void recordCommunicationSample(int device_id, infinirtEvent_t start_event,
                               infinirtEvent_t end_event, uint64_t bytes) {
  if (start_event == nullptr || end_event == nullptr || bytes == 0) {
    return;
  }

  auto &store = communicationStatsStore();
  std::lock_guard<std::mutex> lock(store.mutex);
  store.per_device[device_id].pending.push_back(
      PendingCommunicationSample{static_cast<cudaEvent_t>(start_event),
                                 static_cast<cudaEvent_t>(end_event), bytes});
}
}
