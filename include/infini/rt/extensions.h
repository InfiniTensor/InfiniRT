#pragma once
#include <infini/rt.h>

namespace infini::rt::runtime {
// Query after selecting a device. These describe the active SDK and device,
// independently of the layout of the original Capabilities return value.
struct ExtensionCapabilities {
  bool host_allocation = false;
  bool async_allocation = false;
  bool capture_query = false;
  bool current_context = false;
  bool stream_context = false;
  bool stream_id = false;
  bool stream_query = false;
  bool stream_priority = false;  // Range and explicit creation.
  bool stream_priority_readback = false;
  bool event_create_flags = false;
  bool event_record_flags = false;
  bool event_wait_flags = false;
  bool last_error = false;
  bool graph_exec_update = false;
  bool graph_task_update = false;
};
ExtensionCapabilities GetExtensionCapabilities();

// Maintenance point before context teardown. Retry deferred Storage releases
// in this context first (may synchronize the device), then detach the idle
// raw client. Live pointers prevent detachment but do not undo successful
// retries. Other Arena clients keep their leases.
Error ReleaseMemoryPool();

struct GraphContext {
  // Current identifies the active context without certifying stream ownership.
  enum class Scope { Unknown, Device, Native, Current };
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
Error StreamGetPriority(Stream, int*);
Error StreamGetId(Stream, unsigned long long*);
Error StreamQuery(Stream);
Error PeekAtLastError();
Error GetLastError();
Error EventRecordWithFlags(Event, Stream, unsigned flags);

Error StreamGetCaptureState(Stream, CaptureState*);
#ifdef INFINI_RT_HAS_GRAPH_API
struct CaptureResult {
  Error status;
  Graph graph;
  CaptureState state;
};
CaptureResult StreamEndCaptureChecked(Stream);
Error GraphExecUpdate(GraphExec, Graph);
using GraphTaskGroup = void*;
Error GraphTaskGroupBegin(Stream);
Error GraphTaskGroupEnd(Stream, GraphTaskGroup*);
Error GraphTaskUpdateBegin(Stream, GraphTaskGroup);
Error GraphTaskUpdateEnd(Stream);
#endif
}  // namespace infini::rt::runtime
