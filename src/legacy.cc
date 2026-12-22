#include <infini/rt/device_guard.h>
#include <infinirt.h>

#if defined(WITH_NVIDIA) || defined(WITH_ILUVATAR) || defined(WITH_HYGON)
#include "legacy_snapshot.h"
#endif

namespace infini::rt {
Device::Type legacy_device_type();
}

namespace {
using namespace infini::rt;
using Type = Device::Type;
namespace r = infini::rt::runtime;
constexpr auto unsupported = INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
constexpr auto success = INFINI_STATUS_SUCCESS;
constexpr auto invalid = INFINI_STATUS_NULL_POINTER;
constexpr auto failure = INFINI_STATUS_INTERNAL_ERROR;

// Kunlun and Hygon have different ordinal values in the two interfaces.
constexpr Type types[] = {Type::kCpu,      Type::kNvidia, Type::kCambricon,
                          Type::kAscend,   Type::kMetax,  Type::kMoore,
                          Type::kIluvatar, Type::kKunlun, Type::kHygon,
                          Type::kCount,    Type::kCount};
static_assert(sizeof(types) / sizeof(*types) == INFINI_DEVICE_TYPE_COUNT);

template <Type... T>
bool enabled(Type type, List<T...>) {
  return ((type == T && DeviceEnabled<T>::value) || ...);
}

bool available(infiniDevice_t d) {
  return static_cast<unsigned>(d) < INFINI_DEVICE_TYPE_COUNT &&
         enabled(types[d], AllDeviceTypes{});
}

r::Stream stream(void* s) { return reinterpret_cast<r::Stream>(s); }
infiniStatus_t status(r::Error e) {
  return e == r::kSuccess ? success : failure;
}

// Preserve the historical default for a C-first thread. Once selected, both
// APIs use the same dispatch state. Never let an SDK exception cross the ABI.
template <class F>
infiniStatus_t call(F fn) noexcept {
  try {
    return fn(legacy_device_type());
  } catch (...) {
    return failure;
  }
}
bool blocking_allocation(Type type) {
#if defined(WITH_ASCEND) || defined(WITH_MOORE) || defined(WITH_CAMBRICON)
  return true;
#else
  return type == Type::kCpu;
#endif
}
constexpr r::MemcpyKind kinds[] = {r::kMemcpyHostToHost, r::kMemcpyHostToDevice,
                                   r::kMemcpyDeviceToHost,
                                   r::kMemcpyDeviceToDevice};
}  // namespace

infiniStatus_t infinirtInit() {
  return call([](Type) {
#ifdef WITH_ASCEND
    int count;
    return status(r::GetDeviceCount(Type::kAscend, &count));
#else
    return success;
#endif
  });
}

infiniStatus_t infinirtGetDeviceCount(infiniDevice_t d, int* n) {
  if (!n) return invalid;
  if (static_cast<unsigned>(d) >= INFINI_DEVICE_TYPE_COUNT) return unsupported;
  if (!available(d)) {
    *n = 0;
    return success;
  }
  return call([&](Type) { return status(r::GetDeviceCount(types[d], n)); });
}

infiniStatus_t infinirtGetAllDeviceCount(int* n) {
  if (!n) return invalid;
  for (int i = 0; i < INFINI_DEVICE_TYPE_COUNT; ++i) {
    auto s = infinirtGetDeviceCount(static_cast<infiniDevice_t>(i), n + i);
    if (s != success) return s;
  }
  return success;
}

infiniStatus_t infinirtSetDevice(infiniDevice_t d, int id) {
  if (!available(d)) return unsupported;
  return call([&](Type previous) {
    infini::rt::set_runtime_device_type(types[d]);
    try {
      auto result = status(r::SetDevice(id));
      if (result != success) infini::rt::set_runtime_device_type(previous);
      return result;
    } catch (...) {
      infini::rt::set_runtime_device_type(previous);
      throw;
    }
  });
}

infiniStatus_t infinirtGetDevice(infiniDevice_t* d, int* id) {
  if (!d && !id) return invalid;
  return call([&](Type t) {
    for (int i = 0; i < INFINI_DEVICE_TYPE_COUNT; ++i)
      if (types[i] == t) {
        if (d) *d = static_cast<infiniDevice_t>(i);
        return id ? status(r::GetDevice(id)) : success;
      }
    return unsupported;
  });
}

infiniStatus_t infinirtGetMemInfo(infiniDevice_t d, int id, size_t* free,
                                  size_t* total) {
  if (!free || !total) return invalid;
  if (!available(d)) return unsupported;
#if defined(WITH_ASCEND) || defined(WITH_CAMBRICON) || defined(WITH_KUNLUN) || \
    defined(WITH_MOORE)
  if (d != INFINI_DEVICE_CPU) return unsupported;
#endif
  return call([&](Type) {
    infini::rt::DeviceGuard guard(types[d], id, true);
    return status(r::MemGetInfo(free, total));
  });
}

infiniStatus_t infinirtGetDeviceResourceSnapshot(
    infiniDevice_t d, int id, infinirtDeviceResourceSnapshot_t* out) {
  if (!out) return invalid;
  if (!available(d)) return unsupported;
  return call([&](Type) {
    *out = {};
    out->device_type = d;
    out->device_id = id;
    auto s = infinirtGetMemInfo(d, id, &out->free_bytes, &out->total_bytes);
    if (s != success) return s;
    if (out->total_bytes >= out->free_bytes)
      out->used_bytes = out->total_bytes - out->free_bytes;
    out->valid_fields = INFINIRT_RESOURCE_FIELD_MEMORY_CAPACITY;
#if defined(WITH_NVIDIA) || defined(WITH_ILUVATAR) || defined(WITH_HYGON)
    if (d != INFINI_DEVICE_CPU) {
#if !defined(_WIN32) && (defined(WITH_NVIDIA) || defined(WITH_ILUVATAR))
      tryPopulateNvmlUtilization(id, out);
#endif
      populateCommunicationSnapshot(id, out);
    }
#endif
    return success;
  });
}

infiniStatus_t infinirtDeviceSynchronize() {
  return call([](Type) { return status(r::DeviceSynchronize()); });
}
infiniStatus_t infinirtStreamCreate(void** out) {
  if (!out) return invalid;
  return call([&](Type) {
    r::Stream s{};
    auto e = status(r::StreamCreate(&s));
    if (e == success) *out = s;
    return e;
  });
}
infiniStatus_t infinirtStreamDestroy(void* s) {
  return call([&](Type) { return status(r::StreamDestroy(stream(s))); });
}
infiniStatus_t infinirtStreamSynchronize(void* s) {
  return call([&](Type) { return status(r::StreamSynchronize(stream(s))); });
}
infiniStatus_t infinirtStreamWaitEvent(void* s, void* event) {
  return call([&](Type t) {
    if (t == Type::kCpu) return INFINI_STATUS_NOT_IMPLEMENTED;
    return event ? status(r::StreamWaitEvent(stream(s), event, 0)) : invalid;
  });
}
infiniStatus_t infinirtEventCreate(void** out) {
  if (!out) return invalid;
  return call([&](Type) { return status(r::EventCreate(out)); });
}
infiniStatus_t infinirtEventCreateWithFlags(void** out, uint32_t flags) {
  if (!out) return invalid;
  return call([&](Type t) {
#if defined(WITH_ASCEND) || defined(WITH_CAMBRICON) || defined(WITH_KUNLUN) || \
    defined(WITH_MOORE)
    if (t != Type::kCpu) return INFINI_STATUS_NOT_IMPLEMENTED;
#endif
    unsigned native = ((flags & INFINIRT_EVENT_DISABLE_TIMING) ? 2u : 0u) |
                      ((flags & INFINIRT_EVENT_BLOCKING_SYNC) ? 1u : 0u);
    return status(r::EventCreateWithFlags(out, native));
  });
}
infiniStatus_t infinirtEventRecord(void* event, void* s) {
  if (!event) return invalid;
  return call([&](Type) { return status(r::EventRecord(event, stream(s))); });
}
infiniStatus_t infinirtEventQuery(void* event, infinirtEventStatus_t* out) {
  if (!event || !out) return invalid;
  return call([&](Type) {
#ifdef WITH_KUNLUN
    if (infini::rt::runtime_device_type() == Type::kKunlun)
      return INFINI_STATUS_NOT_IMPLEMENTED;
#endif
    auto e = r::EventQuery(event);
    if (e == r::kSuccess)
      *out = INFINIRT_EVENT_COMPLETE;
    else if (r::IsEventNotReady(e))
      *out = INFINIRT_EVENT_NOT_READY;
    else
      return failure;
    return success;
  });
}
infiniStatus_t infinirtEventSynchronize(void* event) {
  if (!event) return invalid;
  return call([&](Type) { return status(r::EventSynchronize(event)); });
}
infiniStatus_t infinirtEventDestroy(void* event) {
  return call([&](Type) { return status(r::EventDestroy(event)); });
}
infiniStatus_t infinirtEventElapsedTime(float* ms, void* start, void* end) {
  if (!ms || !start || !end) return invalid;
  return call([&](Type t) {
#if defined(WITH_ASCEND) || defined(WITH_CAMBRICON) || defined(WITH_KUNLUN)
    if (t != Type::kCpu) return INFINI_STATUS_NOT_IMPLEMENTED;
#endif
    return status(r::EventElapsedTime(ms, start, end));
  });
}
infiniStatus_t infinirtMalloc(void** p, size_t n) {
  if (!p) return invalid;
  return call([&](Type) { return status(r::Malloc(p, n)); });
}
infiniStatus_t infinirtMallocHost(void** p, size_t n) {
  if (!p) return invalid;
  return call([&](Type t) {
#ifdef WITH_ASCEND
    if (t == Type::kAscend) return status(aclrtMallocHost(p, n));
#elif defined(WITH_CAMBRICON)
    if (t == Type::kCambricon) return status(cnrtHostMalloc(p, n));
#endif
    return status(r::MallocHost(p, n));
  });
}
infiniStatus_t infinirtFree(void* p) {
  return call([&](Type) { return status(r::Free(p)); });
}
infiniStatus_t infinirtFreeHost(void* p) {
  return call([&](Type t) {
#ifdef WITH_ASCEND
    if (t == Type::kAscend) return status(aclrtFreeHost(p));
#elif defined(WITH_CAMBRICON)
    if (t == Type::kCambricon) return status(cnrtFreeHost(p));
#endif
    return status(r::FreeHost(p));
  });
}
infiniStatus_t infinirtMallocAsync(void** p, size_t n, void* s) {
  if (!p) return invalid;
  return call([&](Type t) {
    return status(blocking_allocation(t) ? r::Malloc(p, n)
                                         : r::MallocAsync(p, n, stream(s)));
  });
}
infiniStatus_t infinirtFreeAsync(void* p, void* s) {
  return call([&](Type t) {
    return status(blocking_allocation(t) ? r::Free(p)
                                         : r::FreeAsync(p, stream(s)));
  });
}
infiniStatus_t infinirtMemcpy(void* dst, const void* src, size_t n,
                              infinirtMemcpyKind_t kind) {
  if (static_cast<unsigned>(kind) > 3) return INFINI_STATUS_BAD_PARAM;
  if (!n) return success;
  if (!dst || !src) return invalid;
  return call(
      [&](Type) { return status(r::Memcpy(dst, src, n, kinds[kind])); });
}
infiniStatus_t infinirtMemcpyAsync(void* dst, const void* src, size_t n,
                                   infinirtMemcpyKind_t kind, void* s) {
  if (static_cast<unsigned>(kind) > 3) return INFINI_STATUS_BAD_PARAM;
  if (!n) return success;
  if (!dst || !src) return invalid;
  return call([&](Type t) {
    return status(t == Type::kCpu
                      ? r::Memcpy(dst, src, n, kinds[kind])
                      : r::MemcpyAsync(dst, src, n, kinds[kind], stream(s)));
  });
}
infiniStatus_t infinirtMemset(void* p, int value, size_t n) {
  if (!n) return success;
  if (!p) return invalid;
  return call([&](Type) { return status(r::Memset(p, value, n)); });
}
infiniStatus_t infinirtMemsetAsync(void* p, int value, size_t n, void* s) {
  if (!n) return success;
  if (!p) return invalid;
  return call([&](Type t) {
    return status(t == Type::kCpu ? r::Memset(p, value, n)
                                  : r::MemsetAsync(p, value, n, stream(s)));
  });
}

#if defined(INFINI_RT_HAS_GRAPH_API) && !defined(WITH_CAMBRICON) && \
    !defined(WITH_KUNLUN)
#define LEGACY_GRAPH(expr)                   \
  return call([&](Type t) {                  \
    if (t == Type::kCpu) return unsupported; \
    return status(expr);                     \
  })
#else
#define LEGACY_GRAPH(expr) return unsupported
#endif
infiniStatus_t infinirtStreamBeginCapture(void* s,
                                          infinirtStreamCaptureMode_t mode) {
  if (static_cast<unsigned>(mode) > 2) return INFINI_STATUS_BAD_PARAM;
  LEGACY_GRAPH(r::StreamBeginCapture(stream(s),
                                     static_cast<r::StreamCaptureMode>(mode)));
}
infiniStatus_t infinirtStreamEndCapture(void* s, void** graph) {
  LEGACY_GRAPH(graph ? r::StreamEndCapture(stream(s), graph)
                     : static_cast<r::Error>(1));
}
infiniStatus_t infinirtGraphDestroy(void* graph) {
#ifdef WITH_ASCEND
  // Historical ACL ownership transfers to the executable at instantiate.
  if (infini::rt::legacy_device_type() == Type::kAscend) return success;
#endif
  LEGACY_GRAPH(r::GraphDestroy(graph));
}
infiniStatus_t infinirtGraphInstantiate(void** exec, void* graph, void** node,
                                        char* log, size_t size) {
#if defined(WITH_NVIDIA) && CUDART_VERSION < 13000
  if (node || log || size)
    return call([&](Type t) {
      if (t != Type::kNvidia) return unsupported;
      return status(cudaGraphInstantiate(
          reinterpret_cast<cudaGraphExec_t*>(exec),
          static_cast<cudaGraph_t>(graph),
          reinterpret_cast<cudaGraphNode_t*>(node), log, size));
    });
#endif
#ifdef WITH_ASCEND
  if (node) *node = nullptr;
#endif
  LEGACY_GRAPH(r::GraphInstantiate(exec, graph));
}
infiniStatus_t infinirtGraphExecDestroy(void* exec) {
#ifdef WITH_ASCEND
  LEGACY_GRAPH(r::GraphDestroy(exec));
#else
  LEGACY_GRAPH(r::GraphExecDestroy(exec));
#endif
}
infiniStatus_t infinirtGraphLuanch(void* exec, void* s) {
  LEGACY_GRAPH(r::GraphLaunch(exec, stream(s)));
}
