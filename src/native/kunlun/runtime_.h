#ifndef INFINI_RT_KUNLUN_RUNTIME__H_
#define INFINI_RT_KUNLUN_RUNTIME__H_

#include <algorithm>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

// clang-format off
#include <xpu/runtime.h>
#include <xpu/runtime_ex.h>
// clang-format on

#include "native/kunlun/device_.h"
#include "runtime.h"

namespace infini::rt::runtime {

/// Kunlun XPU runtime (XRE `libxpurt`).
///
/// Wraps the `xpu_*` C API in the CRTP `Runtime` interface. XRE exposes no
/// graph capture and no elapsed-time measurement: event query IS available
/// (EventQuery forwards to `xpu_event_query`), memset is emulated with
/// chunked H2D copies from a host staging buffer, and the unsupported graph
/// entry points are simply absent from this specialization so the generated
/// dispatch omits them for this device.
template <>
struct Runtime<Device::Type::kKunlun>
    : DeviceRuntime<Runtime<Device::Type::kKunlun>> {
  using Error = int;

  using Stream = XPUStream;

  using Event = XPUEvent;

  static constexpr Device::Type kDeviceType = Device::Type::kKunlun;

  static constexpr Error kSuccess = XPU_SUCCESS;

  // xpu_event_query reports this while the recorded work is still in
  // flight (measured on the P800; success is 0). Callers must treat it
  // as "not ready yet", not as a hard error. Not part of the public
  // XPUERR_* enum — the driver returns it raw.
  static constexpr Error kEventNotReady = -600;

  static constexpr auto SetDevice = xpu_set_device;

  static constexpr auto GetDevice = xpu_current_device;

  static constexpr auto GetDeviceCount = xpu_device_count;

  // `xpu_wait()` fences the default stream only (verified on the P800,
  // PR #57), so no whole-device contract can be honored here.
  static constexpr bool kDeviceSynchronizeSupported = false;
  static constexpr bool kMemoryInfoSupported = false;
  static constexpr bool kDeviceScopedAllocations = true;
  static constexpr Error kUnsupportedMemoryPolicy = XPUERR_NOSUPPORT;

  static Error DeviceSynchronize() {
    // XRE has no whole-device synchronize: `xpu_wait()` waits ONLY on the
    // default stream — verified on the P800 with a backlog of async copies
    // queued on a side stream (the wait returned immediately while the
    // side-stream work was still running), despite third-party code
    // (KsanaLLM) documenting it as a whole-device sync. Streams created
    // directly through the vendor API are invisible to this wrapper, so no
    // implementation here can honor the device-wide contract; return
    // unsupported rather than a success that reads as "every stream
    // drained". Callers that must fence one stream use StreamSynchronize
    // on it.
    return XPUERR_NOSUPPORT;
  }

  static constexpr auto Malloc = [](void** ptr, std::size_t size) -> Error {
    return xpu_malloc(ptr, static_cast<std::uint64_t>(size));
  };

  static constexpr auto MallocHost = [](void** ptr, std::size_t size) -> Error {
    return xpu_host_alloc(ptr, static_cast<std::uint64_t>(size), 0);
  };

  // XRE has no stream-ordered allocation; fall back to sync allocation,
  // mirroring the legacy backend.
  static constexpr auto MallocAsync = [](void** ptr, std::size_t size,
                                         Stream) -> Error {
    return xpu_malloc(ptr, static_cast<std::uint64_t>(size));
  };

  static constexpr auto Free = xpu_free;

  static constexpr auto FreeHost = xpu_host_free;

  // XRE has no stream-ordered free. Unlike cudaFreeAsync, xpu_free
  // reclaims WITHOUT fencing — measured on the P800: with a 512MB backlog
  // queued on a side stream, the freed block returned in 0.0 ms while the
  // backlog was still running, so a plain xpu_free here could hand the
  // block back while a kernel on `stream` is still writing it. Drain the
  // stream first, then free synchronously: this blocks on any unrelated
  // backlog already queued on `stream` (the honest cost of a synchronous
  // allocator), but memory is never recycled under an in-flight producer.
  // On wait failure the block is kept alive and the error is returned.
  // Note the fence covers only `stream` itself: cross-stream producers
  // must be ordered by the caller, as with cudaFreeAsync.
  static Error FreeAsync(void* ptr, Stream stream) {
    if (Error err = xpu_wait(stream); err != kSuccess) return err;
    return xpu_free(ptr);
  }

  static Error MemGetInfo(std::size_t* free, std::size_t* total) {
    // Zero-init before returning NOSUPPORT: a caller that ignores the return
    // value must never read uninitialized memory.
    if (free != nullptr) *free = 0;
    if (total != nullptr) *total = 0;
    return XPUERR_NOSUPPORT;
  }

  static Error Memcpy(void* dst, const void* src, std::size_t count, int kind) {
    switch (kind) {
      case kMemcpyHostToHost:
        std::memcpy(dst, src, count);
        return kSuccess;
      case kMemcpyHostToDevice:
        return xpu_memcpy(dst, src, static_cast<std::uint64_t>(count),
                          XPU_HOST_TO_DEVICE);
      case kMemcpyDeviceToHost:
        return xpu_memcpy(dst, src, static_cast<std::uint64_t>(count),
                          XPU_DEVICE_TO_HOST);
      case kMemcpyDeviceToDevice:
        return xpu_memcpy(dst, src, static_cast<std::uint64_t>(count),
                          XPU_DEVICE_TO_DEVICE);
      default:
        return XPUERR_INVALID_PARAM;
    }
  }

  static Error MemcpyAsync(void* dst, const void* src, std::size_t count,
                           int kind, Stream stream) {
    switch (kind) {
      case kMemcpyHostToHost:
        std::memcpy(dst, src, count);
        return kSuccess;
      case kMemcpyHostToDevice:
        return xpu_memcpy_async(dst, src, static_cast<std::uint64_t>(count),
                                XPU_HOST_TO_DEVICE, stream);
      case kMemcpyDeviceToHost:
        return xpu_memcpy_async(dst, src, static_cast<std::uint64_t>(count),
                                XPU_DEVICE_TO_HOST, stream);
      case kMemcpyDeviceToDevice:
        return xpu_memcpy_async(dst, src, static_cast<std::uint64_t>(count),
                                XPU_DEVICE_TO_DEVICE, stream);
      default:
        return XPUERR_INVALID_PARAM;
    }
  }

  /// XRE exposes no memset API: emulate it with chunked H2D copies from a
  /// host staging buffer filled with the requested byte value. The staging
  /// buffer stays bounded (16 MiB) regardless of the fill size, matching the
  /// legacy backend implementation.
  static Error Memset(void* ptr, int value, std::size_t count) {
    if (ptr == nullptr) {
      return XPUERR_INVALID_PARAM;
    }
    if (count == 0) {
      return kSuccess;
    }

    static std::mutex staging_mutex;
    static std::vector<std::uint8_t> staging_buffer;
    constexpr std::size_t kStagingBytes = 16ULL * 1024 * 1024;

    std::lock_guard<std::mutex> lock(staging_mutex);

    const std::size_t chunk = std::min(count, kStagingBytes);
    if (staging_buffer.size() < chunk) {
      staging_buffer.resize(chunk);
    }
    std::memset(staging_buffer.data(), value, chunk);

    auto* dst = static_cast<std::uint8_t*>(ptr);
    for (std::size_t done = 0; done < count;) {
      const std::size_t n = std::min(chunk, count - done);
      const Error status =
          xpu_memcpy(dst + done, staging_buffer.data(),
                     static_cast<std::uint64_t>(n), XPU_HOST_TO_DEVICE);
      if (status != kSuccess) {
        return status;
      }
      done += n;
    }
    return kSuccess;
  }

  // XRE has no async memset; fall back to the (host-blocking) sync fill.
  static Error MemsetAsync(void* ptr, int value, std::size_t count, Stream) {
    return Memset(ptr, value, count);
  }

  static constexpr auto StreamCreate = [](Stream* stream) -> Error {
    return xpu_stream_create(stream);
  };

  static constexpr auto StreamDestroy = [](Stream stream) -> Error {
    return xpu_stream_destroy(stream);
  };

  static constexpr auto StreamSynchronize = [](Stream stream) -> Error {
    return xpu_wait(stream);
  };

  // The generated dispatch bridges `StreamWaitEvent(stream, event, flags)`;
  // XRE has no flags parameter, so it is ignored.
  static Error StreamWaitEvent(Stream stream, Event event, unsigned int) {
    return xpu_stream_wait_event(stream, event);
  }

  static constexpr auto EventCreate = [](Event* event) -> Error {
    return xpu_event_create(event);
  };

  // XRE exposes no flag variants; ignore flags and create a plain event
  // (the flags the other backends accept only tune timing/busy-wait).
  static Error EventCreateWithFlags(Event* event, unsigned int /*flags*/) {
    return xpu_event_create(event);
  }

  static constexpr auto EventRecord = [](Event event, Stream stream) -> Error {
    return xpu_event_record(event, stream);
  };

  static Error EventQuery(Event event) { return xpu_event_query(event); }

  static constexpr auto EventSynchronize = [](Event event) -> Error {
    return xpu_event_wait(event);
  };

  static constexpr auto EventDestroy = [](Event event) -> Error {
    return xpu_event_destroy(event);
  };

  // XRE cannot measure elapsed time between events; zero-init the output
  // so a caller that ignores the return value never reads uninitialized
  // memory, then report unsupported.
  static Error EventElapsedTime(float* ms, Event, Event) {
    if (ms != nullptr) *ms = 0.0f;
    return XPUERR_NOSUPPORT;
  }

  // Follow the CPU/backend-neutral convention (0..3); the generated dispatch
  // maps the public MemcpyKind enum onto these via RuntimeMemcpyKind.
  static constexpr int kMemcpyHostToHost = 0;

  static constexpr int kMemcpyHostToDevice = 1;

  static constexpr int kMemcpyDeviceToHost = 2;

  static constexpr int kMemcpyDeviceToDevice = 3;
};

static_assert(Runtime<Device::Type::kKunlun>::Validate());

}  // namespace infini::rt::runtime

#endif
