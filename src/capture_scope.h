#pragma once

#include <stdexcept>

namespace infini::rt::detail {
// The managed recorder uses thread-local capture mode. This guard also
// covers SDKs without a capture status query. Other threads must not use
// the borrowed capture stream until recording finishes.
struct GraphState;
inline thread_local GraphState* recording_graph = nullptr;

inline bool managed_capture_active() noexcept {
  return recording_graph != nullptr;
}

class CaptureScope {
 public:
  explicit CaptureScope(GraphState& graph) {
    if (recording_graph) throw std::logic_error("nested graph capture");
    recording_graph = &graph;
  }
  CaptureScope(const CaptureScope&) = delete;
  CaptureScope& operator=(const CaptureScope&) = delete;
  ~CaptureScope() { recording_graph = nullptr; }
};
}  // namespace infini::rt::detail
