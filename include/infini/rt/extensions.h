#pragma once
#include <infini/rt.h>

namespace infini::rt::runtime {
struct GraphContext {
  enum class Scope { Unknown, Device, Native };
  Scope scope = Scope::Unknown;
  long long native_status = 0;
  Device device;
  void* context = nullptr;
  bool valid() const { return scope != Scope::Unknown && !native_status; }
  bool matches(const GraphContext& other) const {
    return valid() && other.valid() && scope == other.scope &&
           device == other.device && context == other.context;
  }
};
GraphContext CurrentGraphContext(Stream);
Error StreamCreateWithPriority(Stream*, int priority);
Error DeviceGetStreamPriorityRange(int* least, int* greatest);
#ifdef INFINI_RT_HAS_GRAPH_API
enum class CaptureState { Unknown, Detached, Active };
struct CaptureResult {
  Error status;
  Graph graph;
  CaptureState state;
};
CaptureResult StreamEndCaptureChecked(Stream);
#endif
}  // namespace infini::rt::runtime
