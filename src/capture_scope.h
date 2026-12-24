#pragma once

#include <infini/rt/execution.h>

#include <stdexcept>
#include <utility>
#include <vector>

#include "reclamation.h"

namespace infini::rt::detail {
// The managed recorder uses thread-local capture mode. This guard also
// covers SDKs without a capture status query. Other threads must not use
// the borrowed capture stream until recording finishes.
struct GraphState;
// Keep this list on the graph, not on the stack of the recording callback.
// On an unconfirmed end the graph and all its retirements stay together.
struct CaptureRetirements {
  GraphState* graph = nullptr;
  std::vector<Resources> rejected;
  ReclaimNode* pending = nullptr;
  void release() noexcept {
    rejected.clear();
    while (pending) {
      auto* item = pending;
      pending = item->next;
      item->destroy(item);
    }
  }
};

inline thread_local CaptureRetirements* recording = nullptr;

inline bool managed_capture_active() noexcept {
  return recording != nullptr;
}

class CaptureScope {
 public:
  explicit CaptureScope(CaptureRetirements& retirements) {
    if (recording) throw std::logic_error("nested graph capture");
    recording = &retirements;
  }
  static bool defer(ReclaimNode* node) noexcept {
    if (!recording) return false;
    node->next = std::exchange(recording->pending, node);
    return true;
  }
  CaptureScope(const CaptureScope&) = delete;
  CaptureScope& operator=(const CaptureScope&) = delete;
  ~CaptureScope() { recording = nullptr; }
};
}  // namespace infini::rt::detail
