#pragma once
#include "event_ops.h"

namespace infini::rt::detail {
// Both streams belong to the selected device and have been checked for
// capture by the caller. A completed producer needs no event at all.
inline void OrderAfter(runtime::Stream target, runtime::Stream source,
                       bool can_query) {
  if (source == target) return;
#ifdef WITH_ASCEND
  // CANN can report COMPLETE while prior asynchronous writes are still
  // invisible to another stream. A status query is not a memory fence.
  can_query = false;
#endif
  if (can_query) {
    auto status = runtime::StreamQuery(source);
    if (status == runtime::kSuccess) return;
    if (!runtime::IsEventNotReady(status))
      Check(status, "query producer stream");
  }
  EventOps ops;
  auto event = ops.create();
  try {
    ops.record(event, source);
    Check(runtime::StreamWaitEvent(target, event, 0), "order dependent stream");
  } catch (...) {
    (void)runtime::EventDestroy(event);
    throw;
  }
  ops.destroy(event);
}
}  // namespace infini::rt::detail
