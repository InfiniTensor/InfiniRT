#pragma once

#include <stdexcept>

namespace infini::rt::detail {
// The managed recorder uses thread-local capture mode. This guard also
// covers SDKs without a capture status query. Other threads must not use
// the borrowed capture stream until recording finishes.
inline thread_local bool recording_graph = false;

inline bool managed_capture_active() noexcept { return recording_graph; }

class CaptureScope {
 public:
  CaptureScope() {
    if (recording_graph) throw std::logic_error("nested graph capture");
    recording_graph = true;
  }
  CaptureScope(const CaptureScope&) = delete;
  CaptureScope& operator=(const CaptureScope&) = delete;
  ~CaptureScope() { recording_graph = false; }
};
}  // namespace infini::rt::detail
