#ifndef INFINI_RT_ASCEND_RUNTIME__H_
#define INFINI_RT_ASCEND_RUNTIME__H_

#include <dlfcn.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// clang-format off
#include "acl/acl.h"
// clang-format on

#include "native/ascend/device_.h"
#include "runtime.h"

namespace infini::rt::runtime {

template <>
struct Runtime<Device::Type::kAscend>
    : GraphRuntime<Runtime<Device::Type::kAscend>> {
  using Error = aclError;

  using Stream = aclrtStream;

  using Graph = void*;

  using GraphExec = void*;

  using GraphTaskGroup = void*;

  using Event = void*;

  using StreamCaptureMode = int;

  static constexpr Device::Type kDeviceType = Device::Type::kAscend;

  static constexpr Error kSuccess = ACL_SUCCESS;
  static constexpr Error kEventNotReady = ACL_ERROR_RT_EVENT_NOT_COMPLETE;

  static Error SetDevice(int device) {
    const auto status = EnsureInitialized();
    return status == kSuccess ? aclrtSetDevice(device) : status;
  }

  static constexpr auto GetDevice = aclrtGetDevice;

  static auto GetDeviceCount(int* count) {
    assert(count != nullptr);
    const auto initialized = EnsureInitialized();
    if (initialized != kSuccess) return initialized;
    std::uint32_t device_count = 0;
    auto status = aclrtGetDeviceCount(&device_count);
    *count = static_cast<int>(device_count);
    return status;
  }

  static constexpr auto DeviceSynchronize = aclrtSynchronizeDevice;

  static constexpr auto Malloc = [](void** ptr, std::size_t size) {
    return aclrtMalloc(ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  };

  static constexpr auto MallocHost = aclrtMallocHost;

  static Error MallocAsync(void**, std::size_t, Stream) {
    return Unsupported();
  }

  static constexpr auto Free = aclrtFree;

  static constexpr auto FreeHost = aclrtFreeHost;

  static Error FreeAsync(void*, Stream) { return Unsupported(); }

  static Error MemGetInfo(std::size_t*, std::size_t*) { return Unsupported(); }

  static constexpr auto Memcpy = [](void* dst, const void* src,
                                    std::size_t count, aclrtMemcpyKind kind) {
    return aclrtMemcpy(dst, count, src, count, kind);
  };

  static constexpr auto MemcpyAsync = [](void* dst, const void* src,
                                         std::size_t count,
                                         aclrtMemcpyKind kind, Stream stream) {
    return aclrtMemcpyAsync(dst, count, src, count, kind, stream);
  };

  static constexpr auto kMemcpyHostToHost = ACL_MEMCPY_HOST_TO_HOST;

  static constexpr auto kMemcpyHostToDevice = ACL_MEMCPY_HOST_TO_DEVICE;

  static constexpr auto kMemcpyDeviceToHost = ACL_MEMCPY_DEVICE_TO_HOST;

  static constexpr auto kMemcpyDeviceToDevice = ACL_MEMCPY_DEVICE_TO_DEVICE;

  static constexpr auto Memset = [](void* ptr, int value, std::size_t count) {
    return aclrtMemset(ptr, count, value, count);
  };

  static constexpr auto MemsetAsync = [](void* ptr, int value,
                                         std::size_t count, Stream stream) {
    return aclrtMemsetAsync(ptr, count, value, count, stream);
  };

  static constexpr auto StreamCreate = aclrtCreateStream;

  static constexpr auto StreamDestroy = aclrtDestroyStream;

  static constexpr auto StreamSynchronize = aclrtSynchronizeStream;

  static Error StreamWaitEvent(Stream stream, Event event, unsigned int flags) {
    return flags == 0 ? aclrtStreamWaitEvent(stream, event) : Unsupported();
  }

  static Error EventCreate(Event* event) { return aclrtCreateEvent(event); }

  static Error EventCreateWithFlags(Event* event, unsigned int flags) {
    return flags == 0 ? EventCreate(event)
                      : aclrtCreateEventExWithFlag(event, flags);
  }

  static Error EventRecord(Event event, Stream stream) {
    return aclrtRecordEvent(event, stream);
  }

  static Error EventQuery(Event event) {
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    const auto result = aclrtQueryEventStatus(event, &status);
    if (result != kSuccess) return result;
    return status == ACL_EVENT_RECORDED_STATUS_COMPLETE ? kSuccess
                                                        : kEventNotReady;
  }

  static Error EventSynchronize(Event event) {
    return aclrtSynchronizeEvent(event);
  }

  static Error EventDestroy(Event event) { return aclrtDestroyEvent(event); }

  static Error EventElapsedTime(float*, Event, Event) { return Unsupported(); }

  static constexpr StreamCaptureMode kStreamCaptureModeGlobal = 0;

  static constexpr StreamCaptureMode kStreamCaptureModeThreadLocal = 1;

  static constexpr StreamCaptureMode kStreamCaptureModeRelaxed = 2;

  static Error StreamBeginCapture(Stream stream, StreamCaptureMode mode) {
    const auto& api = GraphApi();
    if (!api.Available()) {
      return UnsupportedGraphApi();
    }
    return api.CaptureBegin(stream, mode);
  }

  static Error StreamEndCapture(Stream stream, Graph* graph) {
    assert(graph != nullptr);
    const auto& api = GraphApi();
    if (!api.Available()) {
      return UnsupportedGraphApi();
    }
    int capture_status = 0;
    void* capturing_model_ri = nullptr;
    const auto info_status =
        api.CaptureGetInfo(stream, &capture_status, &capturing_model_ri);
    if (info_status != ACL_SUCCESS) {
      return info_status;
    }
    void* model_ri = nullptr;
    const auto status = api.CaptureEnd(stream, &model_ri);
    if (status != ACL_SUCCESS) {
      return status;
    }
    *graph = model_ri;
    return ACL_SUCCESS;
  }

  static Error GraphDestroy(Graph graph) {
    const auto& api = GraphApi();
    if (api.Destroy == nullptr || graph == nullptr) {
      return ACL_SUCCESS;
    }
    return api.Destroy(graph);
  }

  static Error GraphInstantiate(GraphExec* graph_exec, Graph graph) {
    assert(graph_exec != nullptr);
    *graph_exec = graph;
    return ACL_SUCCESS;
  }

  static Error GraphExecDestroy(GraphExec) { return ACL_SUCCESS; }

  static Error GraphLaunch(GraphExec graph_exec, Stream stream) {
    const auto& api = GraphApi();
    if (!api.Available()) {
      return UnsupportedGraphApi();
    }
    return api.ExecuteAsync(graph_exec, stream);
  }

  // Task updates are optional even when whole-graph capture is available.
  static bool SupportsGraphTaskUpdate() {
    return GraphApi().TaskUpdateAvailable();
  }

  static Error GraphTaskGroupBegin(Stream stream) {
    const auto& api = GraphApi();
    return api.TaskUpdateAvailable() ? api.TaskGroupBegin(stream)
                                     : UnsupportedGraphApi();
  }

  static Error GraphTaskGroupEnd(Stream stream, GraphTaskGroup* group) {
    assert(group != nullptr);
    const auto& api = GraphApi();
    return api.TaskUpdateAvailable() ? api.TaskGroupEnd(stream, group)
                                     : UnsupportedGraphApi();
  }

  static Error GraphTaskUpdateBegin(Stream stream, GraphTaskGroup group) {
    const auto& api = GraphApi();
    return api.TaskUpdateAvailable() ? api.TaskUpdateBegin(stream, group)
                                     : UnsupportedGraphApi();
  }

  static Error GraphTaskUpdateEnd(Stream stream) {
    const auto& api = GraphApi();
    return api.TaskUpdateAvailable() ? api.TaskUpdateEnd(stream)
                                     : UnsupportedGraphApi();
  }

 private:
  static Error EnsureInitialized() {
    // Cache one live epoch; external owners must not finalize while RT is live.
    // No static destructor finalization or post-finalize reinitialization.
    static const Error status = [] {
      const auto result = aclInit(nullptr);
      return result == ACL_ERROR_REPEAT_INITIALIZE ? kSuccess : result;
    }();
    return status;
  }

  struct RiApi {
    using CaptureBeginFn = Error (*)(Stream, int);
    using CaptureGetInfoFn = Error (*)(Stream, int*, void**);
    using CaptureEndFn = Error (*)(Stream, void**);
    using RiExecuteAsyncFn = Error (*)(void*, Stream);
    using RiDestroyFn = Error (*)(void*);
    using StreamTaskFn = Error (*)(Stream);
    using TaskGroupEndFn = Error (*)(Stream, GraphTaskGroup*);
    using TaskUpdateBeginFn = Error (*)(Stream, GraphTaskGroup);

    CaptureBeginFn CaptureBegin = nullptr;
    CaptureGetInfoFn CaptureGetInfo = nullptr;
    CaptureEndFn CaptureEnd = nullptr;
    RiExecuteAsyncFn ExecuteAsync = nullptr;
    RiDestroyFn Destroy = nullptr;
    StreamTaskFn TaskGroupBegin = nullptr;
    TaskGroupEndFn TaskGroupEnd = nullptr;
    TaskUpdateBeginFn TaskUpdateBegin = nullptr;
    StreamTaskFn TaskUpdateEnd = nullptr;

    bool Available() const {
      return CaptureBegin != nullptr && CaptureGetInfo != nullptr &&
             CaptureEnd != nullptr && ExecuteAsync != nullptr &&
             Destroy != nullptr;
    }

    bool TaskUpdateAvailable() const {
      return TaskGroupBegin != nullptr && TaskGroupEnd != nullptr &&
             TaskUpdateBegin != nullptr && TaskUpdateEnd != nullptr;
    }
  };

  static const RiApi& GraphApi() {
    static const RiApi api = [] {
      RiApi loaded{};
      // Some CANN releases do not expose the aclmdlRI* graph symbols in
      // headers or shared objects. Probe them at runtime so non-RI
      // environments can still build and report graph capture as unsupported.
      auto load_symbols = [](void* lib, RiApi* api) {
        auto load = [lib](auto* fn, const char* symbol) {
          if (*fn == nullptr) {
            using Fn = std::remove_reference_t<decltype(*fn)>;
            *fn = reinterpret_cast<Fn>(dlsym(lib, symbol));
          }
        };
        load(&api->CaptureBegin, "aclmdlRICaptureBegin");
        load(&api->CaptureGetInfo, "aclmdlRICaptureGetInfo");
        load(&api->CaptureEnd, "aclmdlRICaptureEnd");
        load(&api->ExecuteAsync, "aclmdlRIExecuteAsync");
        load(&api->Destroy, "aclmdlRIDestroy");
        load(&api->TaskGroupBegin, "aclmdlRICaptureTaskGrpBegin");
        load(&api->TaskGroupEnd, "aclmdlRICaptureTaskGrpEnd");
        load(&api->TaskUpdateBegin, "aclmdlRICaptureTaskUpdateBegin");
        load(&api->TaskUpdateEnd, "aclmdlRICaptureTaskUpdateEnd");
      };

      load_symbols(RTLD_DEFAULT, &loaded);
      if (loaded.Available() && loaded.TaskUpdateAvailable()) {
        return loaded;
      }

      void* lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_NOLOAD);
      if (lib == nullptr) {
        lib = dlopen("libascendcl.so", RTLD_NOW);
      }
      if (lib == nullptr) {
        return loaded;
      }

      load_symbols(lib, &loaded);
      return loaded;
    }();
    return api;
  }

  static Error UnsupportedGraphApi() { return static_cast<Error>(1); }

  static Error Unsupported() { return static_cast<Error>(1); }
};

static_assert(Runtime<Device::Type::kAscend>::Validate());

}  // namespace infini::rt::runtime

#endif
