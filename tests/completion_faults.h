#pragma once

#include <infini/rt/execution.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <utility>

#if defined(__linux__) && defined(INFINI_RT_HAS_GRAPH_API)
// Interpose only the generic entry points in this test executable. Force a
// pending handoff independently of replay speed or SDK host callback support.
namespace infini::rt::runtime {
namespace {
using Backend = generated_detail::DefaultErrorRuntime;
// CNRT uses 1 for not-ready. A query failure must be distinguishable from
// a successful poll of unfinished work on every backend.
constexpr Error injected_error = static_cast<Error>(
    Backend::kEventNotReady == static_cast<Error>(1) ? 2 : 1);
thread_local Completion* observing = nullptr;
thread_local CompletionQueue* collecting = nullptr;
thread_local bool published = false;
thread_local bool pending = false, fail_destroy = false, fail_query = false;
thread_local bool fail_wait = false, fail_create = false, fail_record = false;
thread_local int frees = 0, streams_destroyed = 0, events_destroyed = 0;
thread_local int record_attempts = 0, wait_attempts = 0, query_attempts = 0;
std::atomic<bool> hold_wait{false}, entered_wait{false};
}  // namespace

Error EventCreate(Event* event) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::EventCreate(
        reinterpret_cast<Runtime<Device::Type::kCpu>::Event*>(event)));
#endif
  if (std::exchange(fail_create, false)) return injected_error;
  return Backend::EventCreate(reinterpret_cast<Backend::Event*>(event));
}

Error EventRecord(Event event, Stream stream) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu) {
    using Host = Runtime<Device::Type::kCpu>;
    return static_cast<Error>(
        Host::EventRecord(reinterpret_cast<Host::Event>(event),
                          reinterpret_cast<Host::Stream>(stream)));
  }
#endif
  ++record_attempts;
  if (std::exchange(fail_record, false)) return injected_error;
  return Backend::EventRecord(reinterpret_cast<Backend::Event>(event), stream);
}

// Stop a real waiter while it owns the observation lock, including on
// devices without a stream host callback. Never replace the SDK wait.
Error EventSynchronize(Event event) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(
        Runtime<Device::Type::kCpu>::EventSynchronize(event));
#endif
  ++wait_attempts;
  if (std::exchange(fail_wait, false)) return injected_error;
  if (hold_wait.load()) {
    entered_wait.store(true);
    const auto limit =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (hold_wait.load() && std::chrono::steady_clock::now() < limit)
      std::this_thread::yield();
  }
  return Backend::EventSynchronize(reinterpret_cast<Backend::Event>(event));
}

Error EventQuery(Event event) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::EventQuery(event));
#endif
  ++query_attempts;
  if (pending) return Backend::kEventNotReady;
  if (std::exchange(fail_query, false)) return injected_error;
  return Backend::EventQuery(reinterpret_cast<Backend::Event>(event));
}

Error EventDestroy(Event event) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::EventDestroy(event));
#endif
  if (auto* copy = std::exchange(observing, nullptr)) {
    // Neither completion lock may span a native handle destructor.
    published = copy->query();
    collecting->poll();
  }
  auto status = Backend::EventDestroy(reinterpret_cast<Backend::Event>(event));
  if (status == kSuccess) ++events_destroyed;
  if (status == kSuccess && std::exchange(fail_destroy, false))
    return injected_error;
  return status;
}

Error NativeFree(void* ptr) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::Free(ptr));
#endif
  auto status = Backend::Free(ptr);
  if (status == kSuccess && ptr) ++frees;
  return status;
}

Error NativeFreeAsync(void* ptr, Stream stream) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::FreeAsync(
        ptr, reinterpret_cast<Runtime<Device::Type::kCpu>::Stream>(stream)));
#endif
  auto status =
      Backend::FreeAsync(ptr, reinterpret_cast<Backend::Stream>(stream));
  if (status == kSuccess && ptr) ++frees;
  return status;
}

Error StreamDestroy(Stream stream) {
#ifdef WITH_CPU
  if (runtime_device_type() == Device::Type::kCpu)
    return static_cast<Error>(Runtime<Device::Type::kCpu>::StreamDestroy(
        reinterpret_cast<Runtime<Device::Type::kCpu>::Stream>(stream)));
#endif
  auto status =
      Backend::StreamDestroy(reinterpret_cast<Backend::Stream>(stream));
  if (status == kSuccess) ++streams_destroyed;
  return status;
}
}  // namespace infini::rt::runtime
#endif
