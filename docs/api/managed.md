# Physical tensors and execution

These C++17 interfaces are opt-in. Include `<infini/rt/execution.h>` for the
complete example or `<infini/rt/tensor.h>` for storage and views alone.

```cpp
#include <infini/rt/execution.h>
#include <utility>

void example() {
  using namespace infini::rt;
  Device cpu;
  Tensor x = Tensor::empty(cpu, {{4, 8}, DataType::kFloat32});
  auto columns = x.slice(1, 2, 3);
  const TensorView& borrowed = columns.view();  // shape {4, 3}, strides {8, 1}
  Resources inputs;
  inputs.hold(columns, Access::ReadOnly);
  CompletionQueue queue({cpu, nullptr, 1});
  queue.submit(std::move(inputs), [&] {
    // Consume borrowed synchronously here, or enqueue work on the queue stream.
    (void)borrowed;
  });
  queue.drain();
}
```

## Storage and layout

- `Storage::allocate` owns an allocation. `Storage::import` needs a real
  shared owner with a lifetime covering the exported address. Pass the device,
  accessible capacity in bytes, memory kind and access rights explicitly.
  The caller guarantees the pointer and memory kind. A new import has its own
  identity, even at a recycled address. `region(offset, bytes)` narrows bounds
  and keeps the identity. `retain()` keeps the owner alive. Regions report
  the original allocation size via `retained_bytes()`. Check `valid()` before
  using a storage handle that may have been moved from.
- `Tensor::bind` takes a byte offset within that region. Layout strides are
  signed **element** strides. Empty strides request contiguous order.
  `inspect_layout` checks arithmetic and returns the extent on either side
  of the logical origin, including holes. Check alignment and the full extent
  before using any strided region. A nonzero private format is rejected.
- Slice, permute, contiguous reshape and broadcast share storage. Broadcasting
  produces a read-only view. Treat unknown aliasing conservatively. Use
  `require(Access::ReadWrite)` before writing. Raw pointers and unmodified
  legacy consumers cannot enforce these restrictions for you.
- `view()` borrows the cached descriptor. Keep the tensor alive and unchanged
  while borrowing it. Retaining storage alone protects the data, not a borrowed
  C++ reference. Use `Allocator` to supply storage or execution workspace.
  Graph plans, autograd, operator selection and KV policy stay with the caller.

## Execution and completion

An execution context borrows its stream and allocator. Use an explicit stream
on accelerators and increment the nonzero generation whenever its context or
stream is replaced. Keep them live until all dependent objects are destroyed.
For execution contexts and multi-stream pools, use caller-created streams.
Default streams are unsupported. CUDA builds reject `cudaStreamPerThread`
and `cudaStreamLegacy` when the SDK defines them. A per-thread default
stream can refer to different work when another thread records a fence.
Use `capabilities(device)` to check availability and status before submission.
SDK errors during use remain possible. Check `header_abi == library_abi()` as
a quick diagnostic. Also verify compiler ABI, build flags and actual SDK versions.

Use one queue operation at a time. The queue can be handed to another
thread after the current call returns. Keep the stream and its native
context valid on the receiving thread. Concurrent and recursive calls
are rejected, including calls from owner deleters during CPU submission
even if the callback throws. Hold **every** buffer, workspace and
external owner touched by a submission before enqueuing it. The callback runs
inline. GPU ownership is registered before the callback to cover partial
submission failures. Do not retry a failed operation on a second path.
`poll()` seals pending events and collects completed work. `drain()` waits
even for submissions with empty resource lists or callbacks that threw after
enqueuing work. Keep ordinary queue operations outside graph capture.

Batch and retained byte thresholds trigger collection and can block. Regions
of the same allocation count once per submission at the full retained size.
Separate imports count independently. One large submission can exceed the
byte threshold. Raw shared owners have no byte charge.
Copy assignment preserves the previous batch if copying fails. Moving a
batch leaves its source empty with a zero byte count, ready for reuse.
CPU work completes inline. Destruction can quarantine resources if completion
cannot be established. Log and handle errors from an explicit drain.

If querying or waiting on a recorded batch event fails, the queue keeps the
event and its owners. A later `poll()` or `drain()` retries observation without
repeating the submission. If creating or recording a batch event fails, the
queue rejects new work and retains the unconfirmed batches. In either case,
collection still checks independent completion and graph events before
reporting the error.

For cross-stream access, record a producer event, call the consumer context's
`wait(producer_device, event)` and retain the allocation through the final
use on **each** stream. The caller supplies the actual recording device since
the SDK event handle is untyped. A CPU consumer synchronizes the producing
device's event. CPU work is synchronous. Peer waits stay on the consumer
stream. Host dependencies are rejected during managed capture.

Import pinned buffers as `MemoryKind::PinnedHost` on CPU. A device queue can
retain them and charges the full allocation once per submission. The caller
must provide a compatible pinned allocation and a correctly scoped deleter.
Ordinary pageable host storage remains local to CPU queues.

During managed capture, all queues on the recording thread, including CPU
queues, reject `submit`, `submit_async`, `poll` and `drain`. Submission
callbacks never run in this case. This also applies on SDKs without native
capture queries. Do not share the borrowed stream with another thread
during recording. For direct SDK capture on such backends the caller must
keep queues and memory pools out of capture.

For a `ReusableMemoryPool`, `allocate(size)` continues to use the pool stream.
Use `allocate_on_stream(size, consumer)` to order a different stream after
pool work, including cache hits. Join any outstanding consumer work back
to the pool stream before returning that block. The optional third argument
can reclaim completed allocations on a recognized out-of-memory error.

For a `MultiStreamMemoryPool`, release all live blocks before destruction.
An event destruction error after all consumers finish is reported by `trim()`
or logged during destruction. The pool still releases its backing storage
when all blocks have been recycled. An unconfirmed wait or a failed block
recycle during destruction leaves the pool quarantined.

With `INFINI_RT_HAS_GRAPH_API`, capture only supported work on a dedicated
stream and provide all fixed resources to `CapturedGraph::capture`. Launch
on the original device, stream and generation. Rebuild when addresses or the
plan change. There is no automatic pointer patching or eager retry. An
unconfirmed end of capture requires retiring the affected stream. Graph
destruction waits for outstanding launches before releasing their owners.
Dropping graphs inside a managed recording defers cleanup until the capture
has detached, including when the recording callback throws. If detachment
cannot be confirmed, the outstanding resources stay quarantined.

See [backend extensions](backend_extensions.md) for stream priorities, event
flags, capture recovery, identity checks and graph updates.

## Per-submission completion

Use `CompletionQueue::submit_async` for a specific invocation. The callback
runs inline and enqueues work on the queue stream. CPU work is complete on
return. Each tracked accelerator submission gets a separate event, including
work with no buffer owners. Ordinary `submit` keeps its batched checkpoints.

```cpp
auto done = queue.submit_async(std::move(inputs), enqueue);
if (!done.wait_for(std::chrono::milliseconds(10))) {
  do_other_work();
  done.wait();
}
done.release();
```

- A default or released handle is invalid. Check `valid()` before using
  an optional handle. Querying or waiting on an invalid one throws.
- `query()` polls once. `wait()` blocks. `wait_for` polls using a monotonic
  clock and bounded backoff. A nonpositive duration performs one poll.
  A false result means completion was not observed. Timeout does not cancel
  work. Scheduling, SDK calls and owner cleanup can exceed the time budget.
  Backend errors throw instead of being reported as timeouts.
- Copies share the same completion and may be observed by separate threads.
  Do not modify a handle while another thread uses that same copy. A
  concurrent observer may still be publishing the result when a poll returns
  false. Completion reports device readiness. An owner deleter that started
  on another thread can still be running. Keep the backend context alive
  and usable on the observing thread.
- A successful observation retires the submitted resources. Their deleters
  may run on the observing thread. `release()` drops only this reference.
  The queue retains pending work even when every external handle is gone.
  Call `poll()` or `drain()` to reclaim discarded work and queue entries.
  There is no background worker. If enqueueing or recording the event fails,
  drain the queue before reusing resources. Never repeat a partial submission.
  If destroying an event fails after completion was confirmed, each copy
  of its handle keeps reporting the error. The queue retires that entry,
  continues collecting completed work and reports the cleanup error before
  returning. A subsequent drain skips retired entries. If recording, querying
  or waiting fails, completion remains uncertain and the queue retains the
  affected resources. Destruction may quarantine them.

## Graph replay and retirement

```cpp
auto replay = graph.launch_async(ctx);
auto latest = graph.last_completion();
auto retired = graph.release_async(queue);
do_other_work();
retired.wait();
```

`launch_async` records an exact checkpoint after replay. Older handles keep
their original meaning after another launch. `last_completion()` is empty
before the first launch. Ordinary `launch` incurs no event cost for this
feature. Requesting its completion records a marker on demand and may also
cover later work on that stream. A recording failure after a successful
launch can be recovered with `last_completion()` without launching again.

Waiting for replay alone leaves fixed inputs alive for future replays.
`release_async` consumes the graph and returns a completion for its final
use. Supply a queue on the same device, stream and generation. A completed
or unused graph can retire immediately. Otherwise the queue and completion
own its executable, graph and resources until completion is observed.
If the queue is full, release throws without consuming the graph. Poll or
drain and retry retirement. A released graph cannot be reused. Serialize
operations on a graph and keep observation and release outside capture.
Without explicit retirement the graph destructor retains its blocking
cleanup behavior.

## Existing consumers

Code using `<infini/rt.h>` can continue to use the original `TensorView`
and `infini::rt::runtime::GraphLaunch` on graph-capable builds. The owning
tensor and execution queue are opt-in.

See [consumer checks](../../tests/compat/README.md) for a Linux C++ export
comparison and isolated runtime replacement tests.
