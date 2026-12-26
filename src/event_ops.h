#pragma once
#include <infini/rt.h>

#include <stdexcept>
#include <string>
namespace infini::rt::detail {
struct NativeError : std::runtime_error {
  const runtime::Error status;
  NativeError(runtime::Error error, const char* operation)
      : std::runtime_error(std::string(operation) + ": error=" +
                           std::to_string(static_cast<long long>(error))),
        status(error) {}
};

inline void Check(runtime::Error status, const char* operation) {
  if (status != runtime::kSuccess) throw NativeError(status, operation);
}

struct EventOps {
  runtime::Event create() {
    runtime::Event event{};
    Check(runtime::EventCreate(&event), "create completion event");
    return event;
  }

  void record(runtime::Event event, runtime::Stream stream) {
    Check(runtime::EventRecord(event, stream), "record completion event");
  }

  bool ready(runtime::Event event) {
    const auto status = runtime::EventQuery(event);
    if (status != runtime::kSuccess) {
      if (runtime::IsEventNotReady(status)) return false;
      Check(status, "query completion event");
    }
    return true;
  }

  void wait(runtime::Event event) {
    Check(runtime::EventSynchronize(event), "wait for completion event");
  }

  void destroy(runtime::Event event) {
    Check(runtime::EventDestroy(event), "destroy completion event");
  }
};

}  // namespace infini::rt::detail
