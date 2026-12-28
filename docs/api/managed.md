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
- Slice, narrow, transpose, permute, squeeze, unsqueeze, reshape_view and
  broadcast_to share storage. A reshape may split or merge runs of regularly
  spaced elements, including reverse strides. Crossing a gap fails explicitly. Broadcasting
  produces a read-only view. Treat unknown aliasing conservatively. Use
  `require(Access::ReadWrite)` before writing. Raw pointers and unmodified
  legacy consumers cannot enforce these restrictions for you.
- `view()` borrows the cached descriptor. Keep the tensor alive and unchanged
  while borrowing it. Retaining storage alone protects the data, not a borrowed
  C++ reference. Use `Allocator` to supply storage or execution workspace.
  Graph plans, autograd, operator selection and KV policy stay with the caller.

## Sharing a Tensor

Use `data()` for the logical origin, `mutable_data()` for checked writes,
`nbytes()` for the logical byte count and `span_bytes()` for the address
interval (which can start before the origin). `byte_offset()` is relative
to the current storage region. Never add the offset again to `data()`.
Pass a retained owner to an external framework along with the exact dtype,
device, shape and element strides. Check the consumer supports that layout.
See [the integration test](../../tests/compat/tensor) for examples.

The zero-copy contract covers RT-owned allocations. Frameworks cooperate
on a single writer and any number of readers per allocation, including
all its aliases. A `read_only()` projection restricts checked operations.
A caller holding a raw pointer is responsible for respecting access rights.
For managed accelerator work include `<infini/rt/memory_manager.h>`,
bind once and use the client for both outputs
and workspaces. Each phase below starts **after** the preceding work has
been submitted. Keep the stream handles live until retirement.

```cpp
// memory is a MemoryManager. a, b, c are explicit streams on its device.
auto client = memory.bind(a);
auto t = client.empty({{32, 64}, DataType::kFloat32, {}});
auto workspace = client.allocate(4096);
auto* first = t.mutable_data();  // submit producer on a
const auto* left = t.data(b);   // submit reader on b
const auto* right = t.data(c);  // submit reader on c
auto* next = t.mutable_data(a);  // submit next writer on a after both reads
```

Use the no-stream accessors inside an already ordered phase. They perform
no synchronization. The stream overloads order access to the entire
allocation, including when called on a slice. The original strategy handles
the transition. Use `storage.record_stream(stream, access)` for workspaces.
Retain owners until all uses have been submitted and keep external owners
through completion. A shared owner alone supplies no stream ordering.
Both `Tensor::empty(device, layout)` and `client.empty(layout)` support
these transitions. On an unbound tensor start with `t.mutable_data(a)`
even for the first write. Keep registered streams alive through the last
alias and queue drain. Default device storage creates its dependency state
on the first explicit access. Its ordinary release may synchronize the device.
Prefer a bound client for repeated workspace allocation. An arbitrary
import without a stream-aware owner rejects these transitions.

Use `inspect_view(view)` once before consuming a foreign concrete descriptor.
It checks device, rank, arithmetic, address span and alignment. It cannot
prove the allocation capacity or lifetime. Bind a Storage for those bounds.
Tensor assignment rebinds one handle, preserving all other owners and
read-only restrictions. Reacquire borrowed descriptors and metadata after
assignment. Keep a named Storage while borrowing a data pointer.
Use explicit completion dependencies for externally managed buffers.
See the [InfiniOps integration guide](../infiniops-handoff.md).

`clone` always creates a dense copy. `contiguous` aliases an already
contiguous input and `to` aliases a same-device input. `copy_from`
requires equal shape and dtype and rejects potential overlap except for an
identical view. Copies are blocking. Use `x.clone(client)`,
`x.contiguous(client)`, `out.copy_from(x, client)` or `x.to(device, client)`
to use a bound stream. For device-to-host copies, use
`x.to(cpu, nullptr, source_stream)`. A same-device `to` or already contiguous
`contiguous` returns an alias, without changing policy or ordering a new use.
Use `clone` for independent storage.

A real copy orders prior registered reads and writes on RT device endpoints
once per endpoint. The copying stream must remain live like any registered
stream. Use explicit streams outside graph capture. Submit producer work
before starting the copy. An opaque import or an unregistered pointer use
still requires the caller to order prior accesses. A single-stream pool
accepts only its own stream. Custom strategies without stream ordering
reject a foreign stream. Backends with native 2D copy support can batch
regular rows on the same device stream. This preserves the blocking contract
and needs no staging allocation. Other layouts fall back to individual
contiguous runs. Prefer a specialized kernel for large transposes. Peer
device transfers and implicit conversions are unsupported.

Subregions retain their parent's identity. `t.byte_offset()` is relative
to the current Storage. Use `t.byte_offset(root)` for the cumulative offset
or `s.offset_from(root)` for a region. Both check identity and containment.
Bind slices of the original Storage instead of repeatedly importing pointers.
Each independent import creates a distinct accounting identity, even with
the same address or external lifetime token. Retained bytes count known
bindings and do not measure the exact physical footprint of external owners.

## Execution and completion

For ordinary framework code keep a client binding by value. Reassigning
the original client cannot redirect allocations through this binding.

```cpp
auto exec = ExecutionContext::on(client);
auto temp = exec.workspace(4096);
auto x = exec.empty({{4, 8}, DataType::kFloat32, {}});
auto ctx = exec.borrow();
CompletionQueue queue(ctx);
```

Keep `exec` in place for the lifetime of its borrowed contexts. Copies of
the binding preserve its generation. The explicit borrowing alternative,
`ExecutionContext::on(device, stream, &client)`, requires a stable allocator
address and binding. Copy the same context for queues, capture and replay.
Calling the factory again assigns a different generation.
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
context valid on the receiving thread. Construction checks stream ownership
when the SDK exposes it. A queue with a known native context checks the
active context before running callbacks, polling, draining or accepting a
graph. With only current-context discovery the caller must verify stream
ownership. With neither capability the caller must verify both.
Concurrent and recursive calls
are rejected, including calls from owner deleters during CPU submission
even if the callback throws. Hold **every** buffer, workspace and
external owner touched by a submission before enqueuing it. The callback runs
inline. GPU ownership is registered before the callback to cover partial
submission failures. Do not retry a failed operation on a second path.
`poll()` attempts to seal pending work and collects completed work. `drain()` waits
even for submissions with empty resource lists or callbacks that threw after
enqueuing work. Keep ordinary queue operations outside graph capture.

On Ascend select the stream's native ACL context before each call. Internal
managed operations preserve the caller's current ACL context across nested
device changes. The public `DeviceGuard` alone restores the device ordinal.

Ordinary `submit` calls can share a checkpoint. If later work needs a
signal from an earlier owner's deleter, call `poll()` **before** enqueuing
that work to seal the earlier batch, or use `submit_async` for the earlier
submission. Otherwise the checkpoint may follow the work waiting for the
signal. Sealing alone does not release owners. Keep polling for completion
or drain the queue while the dependent work is pending.

Some SDKs serialize even event recording with a synchronous free on
another stream. During such a release, polling continues to observe existing
checkpoints. A pending ordinary batch can retire without an event only if
the backend reliably confirms stream completion. Otherwise the queue keeps
the batch open. A new submission retries sealing before running its callback
and can report `checkpoint temporarily unavailable` if the batch is still
open. Continue polling and retry that unstarted submission. Use an exact
checkpoint when enqueuing dependent work directly outside the queue.

Batch and retained byte thresholds apply to pending submissions and
can trigger a blocking collection. The same thresholds serve as high
water marks for retired items and cached storage bytes. An individual
retirement or an in-flight batch can exceed them. While above either
mark the next submission or graph transfer throws before invoking the
callback or consuming the graph. A successful `drain()` at a safe boundary
clears the backlog. Observation and polling remain available. Regions
of the same allocation count once per submission at the full retained size.
Separate imports count independently. One large submission can exceed the
byte threshold. Raw shared owners have no byte charge at submission. When
a closed InfiniRT pool transfers its last reference to the queue, its
remaining physical allocations count toward the retirement byte threshold.
Copy assignment preserves the previous batch if copying fails. Moving a
batch leaves its source empty with a zero byte count, ready for reuse.
CPU work completes inline. Destruction can quarantine resources if completion
cannot be established. Log and handle errors from an explicit drain.

If querying or waiting on a recorded batch event fails, the queue keeps the
event and its owners. A later `poll()` or `drain()` retries observation without
repeating the submission. If creating or recording a batch event fails, the
queue retains the open batch and reports the error. The next collection
or submission retries the checkpoint before admitting another callback.
Creation is retried only when there is no event. An unsuccessful record
is never queried or waited on until a subsequent record succeeds.
Earlier sealed batches and independent completions can still retire.
Keep the queue and stream alive and retry `drain()` after correcting a
persistent SDK error. Never resubmit the original callback.

Use `consumer.wait(completion)` with a checkpoint from `submit_async` or
graph replay. This inserts a dependency on the consumer stream for compatible
accelerators. A CPU consumer waits on the host. This does not transfer any
ownership to the consumer queue. Retain its resources separately.
`queue.stats()` snapshots pending batches, retained bytes and a missing
checkpoint under the same serialization rule as polling.
`execution_diagnostics()` reports cumulative quarantine and handle-close
failures in this runtime instance and the last affected device, generation
and available native status. Byte counts cover known storage bindings only.
Unknown completion never authorizes reuse.

For external events, record a producer event, call the consumer context's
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

## Sharing memory across frameworks

Create the Arena once before any implicit accelerator allocation. Keep the
manager alive through application shutdown. Each framework binds its own
borrowed stream and receives a client. A second manager with default options
on the same device and native context joins the reservation in the same
loaded InfiniRT library. A conflicting explicit layout fails at construction.

```cpp
#include <infini/rt/memory_manager.h>
#include <infini/rt/execution.h>

using namespace infini::rt;
void run(Device d, runtime::Stream inference, runtime::Stream training) {
  MemoryPoolOptions options;
  options.capacity_bytes = 256u << 20;
  options.alignment_bytes = 4096;
  MemoryManager memory(d, options);
  {
    auto lm = memory.bind("InfiniLM", inference);
    auto train = memory.bind("InfiniTrain", training,
                             AllocationLifetime::Temporary, 128u << 20);
    auto weights = lm.empty({{128, 128}, DataType::kFloat32, {}});
    auto context = ExecutionContext::on(d, training, &train);
    auto workspace = context.workspace(8192);
    auto* ptr = train.allocate_raw(123);
    train.release(ptr);
  }
  memory.retire_stream(training);
  if (training != inference) memory.retire_stream(inference);
}
```

`bind` creates a distinct account even when names match. Copies of a client
share the same owner and quota. Use `client.stats()` for requested live and
peak bytes, allocation count and failed requests. A nonzero client limit
includes in-flight requests. `memory.stats()` describes the underlying pool,
including allocations by other frameworks, with padding in active bytes.
A client limit is an upper bound, not a reservation of guaranteed capacity.

A raw pointer must be released once through its original client. For
RAII use `client.allocate(bytes)` or `client.empty(layout)`. The final owner keeps
the original strategy alive, including after selecting a different manager
for new requests. An explicit manager never changes the process defaults
used by `runtime::Malloc`, `Storage::allocate` and legacy clients. To share
an accelerator Arena with those entry points, keep their default policy on
Arena and avoid conflicting environment overrides. On CPU use explicit
clients for shared allocations. Other SDK allocators remain outside the pool.

Submit all uses before release. For raw pointers join foreign work back
onto the bound stream first. A shared Arena orders subsequent reuse across
streams. It cannot infer unregistered readers of a live pointer. Drain work and drop
all owners before retiring and destroying an external stream.

### Adding a policy

Implement `MemoryStrategy::allocate(bytes, stream, lifetime)` and pass an
instance to `MemoryManager::custom(device, std::make_unique<MyStrategy>(...))`.
Bind and use the returned manager like the built-in policies. There is no
global factory or mutable default. Return an owning shared pointer with a
nonthrowing deleter. It must order retirement with outstanding uses, including
on another host thread. The manager checks nonempty results and the declared
power-of-two alignment. Strategies that keep stream history must implement
`retire_stream`. Implement `stats` and `trim` to expose pool-specific metrics
and reclamation. See the fixed-slot strategy in `tests/test_memory_manager.cc`.

For automatic stream transitions derive from `StreamOrderedStrategy`.
Implement `record_stream(base, stream, access)` to order all previous writes
before readers and all previous readers and writers before an exclusive
writer. The address is the original allocation base. Retire outstanding uses
before reuse. Plain strategies reject foreign-stream transitions.

Direct and OnDemand have independent caches or retirement state per manager.
Failed final cleanup can be retried with
`MultiStreamMemoryPool::retry_cleanup(device, policy)` in the original
context. A retry only processes that policy. The Arena budget has no entries
for private pools. All strategies still compete for physical device memory.

## Single-stream allocations

```cpp
#include <infini/rt/execution.h>
#include <infini/rt/stream_memory_pool.h>

using namespace infini::rt;
void example(Device device) {
  StreamMemoryPool pool(device);
  ExecutionContext ctx{device, pool.stream(), 1, &pool};
  auto tensor = Tensor::empty(device, {{2, 4}, DataType::kFloat32}, &pool);
  auto workspace = ctx.workspace(1024);
}
```

The pool implements `StreamBoundAllocator`. An owning `Storage` from
`allocate(device, bytes)`, including one held by a tensor or a workspace
region, keeps the pool state and stream alive. Do not manually free this
storage. The context borrows the allocator, so keep the handle alive while
using the context. Join foreign streams before releasing the last owner.

The optional `<infini/rt/reusable_memory_pool.h>` adapter forwards the
historical raw-pointer and capture APIs to this same implementation.
The default adapter shares the configured Arena. For a private cache use
`ReusableMemoryPool(device, MemoryPoolPolicy::OnDemand)`. Direct releases
unpinned blocks to the SDK, so prewarming and releasing a block does not
make it available for allocation inside capture.
For raw pointers, `allocate(size)` uses the pool stream. Return pointers
with `deallocate` while the pool is alive.
Use `allocate_on_stream(size, consumer)` to order a different stream after
pool work, including cache hits. Join any outstanding consumer work back
to the pool stream before returning that block. The optional third argument
can reclaim completed allocations on a recognized out-of-memory error.

## Choosing an allocation policy

On accelerators, the first `StreamMemoryPool`, `MultiStreamMemoryPool`,
`Storage::allocate` or nonempty `runtime::Malloc` or `runtime::MallocAsync`
request initializes the shared Arena. Clients using the same loaded InfiniRT
library, device and native context join it automatically, in any order.
To customize the layout, create an explicit Arena before the first client
and keep its handle alive. A default handle inherits this layout. Conflicting
explicit settings fail without making another reservation.

The runtime reads `INFINIRT_MEMORY_POLICY` once on first use. The choices
are `arena` (default), `direct` and `on_demand`. Set `INFINIRT_ARENA_BYTES`
to a positive decimal capacity in bytes to override automatic sizing for
implicit Arena clients. The default requires safe allocation identity,
capacity information (or an explicit size) and device synchronization for
raw pointers. If a prerequisite is missing, implicit clients use Direct.
An explicit environment policy instead reports the missing capability.
Explicit stream pools can operate without a device-wide fence, because
they track each use. Explicit pool policies take precedence. For example,
`StreamMemoryPool(device, MemoryPoolPolicy::Direct)` selects native backing
for that client. Raw allocation lifetimes and the context shutdown procedure
are described in [Memory functions](runtime.md#memory-functions).

A single-stream client borrows slices on its own stream. The final
logical release returns the slice to the shared pool immediately, with its
stream dependency. A graph lease keeps its exact range until the last pin
and logical owner are gone. When a client retires, the arena retains its
stream across a failed fence or an outstanding transfer. Arena trim and
final cleanup retry the fence before destroying that stream. A failed
context lookup cannot bypass an existing reservation on the device.

Host RAM, pinned host buffers, direct vendor SDK calls and external
allocators remain outside the device Arena. Ordinary requests receive only
their size rounded up to the pool alignment (default 256 bytes). A larger free range is
split and its remainder stays available. Adjacent free slices coalesce
within the same segment. Only whole, idle segments can be freed to the SDK.
`allocate_exact` keeps a separate exact-length index on native backing.
Retain a pointer before its final logical release. Use pin mode and keep
the resulting lease alive through the last replay. Prewarm simultaneously
needed buffers together on the recording stream before starting graph
capture. A capture miss fails even if untouched Arena space remains.

With OnDemand, native segments can double in capacity. A single-stream pool can
replace an idle segment even while other segments hold weights. OnDemand
retains smaller segments for independent streams until trim or pressure.
Only a recognized allocation failure permits one retry at the requested
aligned size. Backends without reliable error attribution check available
memory before speculative growth. With insufficient or unknown headroom,
OnDemand can drain idle segments first. These decisions never change the
reserved capacity of a shared arena.

For workloads with repeated large requests and longer-lived small slices,
optionally set `INFINIRT_ON_DEMAND_SPLIT_BYTES` before creating an OnDemand
multi-stream pool. Use a positive decimal byte count. With automatic stream
reuse and attributable allocation failures, a rounded request below this
boundary skips whole segments at or above it, but can reuse existing
fragments of any size. Small requests grow geometrically up to the largest
aligned size below the boundary. Larger requests retain normal growth.
This can increase native allocation calls and reserved memory. Whole idle
segments remain available for normal eviction on pressure. The default is
unset. Neither fixed reservations nor explicit stream reuse policies change.

| Policy | Backing storage | Release and exhaustion |
| --- | --- | --- |
| `Arena` (default) | One reservation at construction, split into variable lengths rounded to the pool alignment | Return a slice to the pool. No implicit growth, host wait or fallback to the SDK on a miss. |
| `Direct` | One native malloc for each nonempty request, with no reuse index | Join outstanding streams before native free. Queue observation can defer physical cleanup. |
| `OnDemand` | Split and coalesce native segments, use async growth where available | Trim unused blocks under pressure or on explicit request. |

```cpp
MemoryPoolOptions options;
options.free_percent = 80;               // Explicit override based on free bytes
options.alignment_bytes = 512;           // Optional power of two
options.reserve_bytes = 1ull << 30;      // Example operator/system headroom
options.small_region_bytes = 4 << 20;    // Optional isolated small requests
MultiStreamMemoryPool pool(device, options);
auto weights = pool.allocator(stream, AllocationLifetime::Persistent);
auto temporary = pool.allocator(stream);
auto parameters = weights->allocate(device, weight_bytes);
ExecutionContext ctx{device, stream, generation, temporary.get()};
auto scratch = ctx.workspace(workspace_bytes);

// Select a separate baseline for comparison.
MultiStreamMemoryPool baseline(device, {MemoryPoolPolicy::Direct});
```

`alignment_bytes` sets the minimum alignment of **each returned address**.
Use a nonzero power of two. Arena and OnDemand default to 256 bytes.
`StreamMemoryPool(device, {alignment_bytes})` uses the same rule. Omit the
alignment to inherit an existing Arena's choice. Conflicting explicit values
are rejected. Query the effective value with `pool.alignment_bytes()`.
Direct preserves native allocation sizes and addresses unless explicitly
configured (the query returns 1 when no extra alignment is requested).

The pool aligns each native segment's start once and rounds each slice
length up to that boundary. `small_region_bytes` must be a multiple of it.
Explicit capacity is usable space rounded down. A native allocation may need
up to `alignment_bytes - 1` additional bytes per segment. Arena counts this
padding in `device_reserved_bytes`, the device ceiling and headroom checks.
The original SDK pointer is retained for release. OnDemand and standalone
StreamMemoryPool first try the aligned slice size without extra padding.
If a native address falls short of the requested alignment, they release
that segment and use padded allocations for subsequent growth. Every new
base is checked. Cache hits never need this probe.

With the default `free_percent = 0`, an accelerator Arena targets 90% of
total device memory, capped at 95% of free memory. Values 1 through 100
override this target with a percentage of free memory. Both modes leave
at least `reserve_bytes` free at construction and round usable space down
after subtracting any base padding. A nonzero
`capacity_bytes` overrides the percentage. Specify a capacity and leave
`reserve_bytes` at zero on devices without a memory query. CPU pools default
to 64 MiB. The reservation stays until the last owner is reclaimed.

Each device and native context has one arena in the loaded runtime.
Default handles join its configuration, including an explicit capacity.
Incompatible explicit settings fail before any additional reservation.

Older binaries passed `free_percent = 80` with all other fields at their
defaults, even for `MemoryManager(device)`. This exact request may join
an existing automatic Arena. It is indistinguishable from explicitly
setting only `free_percent = 80`. The first creator still determines the
reservation. If the old caller creates it first, 80% of free memory applies.
Joining never resizes an Arena. Other percentages and conflicting capacity,
reserve, alignment, reuse or budget settings are still checked. Upgrade
the shared library before deploying new callers. When rolling back to a
runtime that predates automatic sizing, roll back those callers as well.

On backends with a device-scoped allocation contract, all participants
must use one compatible context per device. When a native context driver
is required, failure to identify a context never permits address sharing
by ordinal alone.

For automatic sizing, an SDK can recommend a whole-page reservation.
InfiniRT rounds the physical size down within both budgets. On Ascend,
the allocator can use large HBM pages for the initial mapping. Unsupported
page queries and unavailable large pages retain the ordinary allocation
path. Explicit capacities, user slices and Direct do not require large pages.

When the last Storage owner disappears during managed capture, cleanup
is deferred until recording has ended. If detachment cannot be confirmed,
the recording retains these resources. If device selection or a fence
fails before a physical free, call `runtime::ReleaseMemoryPool()` at a
safe device-wide maintenance point in the original context to retry.
An uncertain native free is never issued twice.

Set `device_budget_bytes` on the first arena to bound all Arena reservations
on this device in this process and library. Later handles can inherit it
with zero. A conflicting limit fails. Without an explicit limit, the first
percentage reservation freezes the device ceiling at the resulting total
to avoid consuming the remaining headroom repeatedly. For multiple contexts,
set explicit capacities within one ceiling. The budget stays charged through
deferred cleanup and release confirmation. After a failed fence, the next
construction in that context retries cleanup. Once an async free has been
submitted, only the fence may be retried. An ambiguous free quarantines
the reservation and prevents replacement in that context. Check the ceiling
and `device_reserved_bytes` in `stats()`. This is not a system quota.
Provision separate headroom for other processes, Direct and OnDemand,
unmanaged allocations and operator libraries.

For automatic sizing, a driver recommendation for linear allocation can
round the backing reservation down within the available budget. On Cambricon
this selects synchronous allocation and release for the linear segment.
The Arena still tracks dependencies between streams for individual slices.
Explicit capacities keep their requested layout.

On devices that report a preferred page size, an automatically sized
Arena with default alignment can place adjacent large temporaries on
separate pages. The free prefix remains available for other requests.
The hint never enlarges a slice. An explicit capacity or alignment keeps
placement compact.

Allocate weights first. Persistent allocations split from the high end of
a chosen span, temporaries from the low end. Live addresses never move.
The optional small region serves temporaries up to `small_request_limit`
(default 4096 bytes), with overflow to the general region. Larger requests
cannot borrow its space. Use `stats()` to check active and peak bytes,
fragment count and largest indexed free span. Active bytes include padding.
Compare `active_bytes` with `requested_bytes` to measure alignment overhead.
`free_bytes` counts indexed space only. It combines `ready_bytes` and
`pending_bytes` (blocks with a stream history, not necessarily still busy).
`capacity_misses` counts Arena misses without enough indexed bytes.
`layout_misses` counts misses where bytes suffice but no eligible region
has a long enough run. `capacity_bytes` is zero for non-arena policies.

Each free index examines at most one machine word of bits. Equal lengths
share an intrusive list. A split creates at most one neighbor. Adjacent
indexed free spans form a maximal run, even when their producer and
reader histories differ. Two boundary updates suffice because the adjacent
runs were already maximal. Matching histories without readers can also
collapse into a single descriptor. A single-span lookup or release uses
a bounded number of index operations. Pointer and stream hash lookups are
amortized. This excludes host allocation, contention and device work.

A request spanning k distinct histories additionally visits those k slices
and orders their outstanding uses before committing. Each distinct
foreign stream requires at most one wait across the entire request. If a wait fails, all
selected fragments return to the index with their old histories. Unrelated
runs are not scanned. Live allocations and the small-region boundary can
still prevent a contiguous fit. `trim()` waits for retired uses and compacts
their metadata. It never relocates or releases the arena.

The bound allocator implements `StreamBoundAllocator` for tensors and
workspaces. Ordinary `Allocator::allocate(device, bytes)` is unchanged.
`ExecutionContext::workspace` rejects a bound allocator for another stream.
Rebind it when switching streams, including before capture.
Use `pool.record_use(storage, reader)` and `pool.acquire(storage, writer)`
for storage from the adapter. A region orders its entire backing slice.
An unrelated owner is rejected even if its data address is identical.
Keep it alive while its `ExecutionContext` can request storage. A custom
allocator can implement the same interface. To plan a static graph,
compute last uses including consumers on other streams, assign disjoint
regions of a preallocated workspace to overlapping lifetimes, and retain
the workspace in the graph. Different graph executions need independent
scratch or a dependency that serializes accesses. InfiniRT does not infer
tensor liveness from raw stream operations.

## Stream-ordered reuse

`MultiStreamMemoryPool` manages one device/context. Pass live explicit streams
from that context, or null for synchronous CPU. On backends with native
stream ownership checks, construction fails if the pool stream's identity
cannot be established. Restore the context and construct a new pool.
When only current-context queries are available, the pool checks the
active context before allocation, stream handoff and trim. The caller
remains responsible for the ownership of each borrowed stream.
Keep streams and context alive until the last backing is reclaimed or
call `retire_stream(stream)` before destroying a borrowed stream. First
stop submissions, release its owners and drain associated queues. Retirement
temporarily closes admission to that pool, waits for in-flight claims and
rollbacks and checks live owners. Retry on failure before destroying the
stream. Other pool operations can fail with a logic error during retirement.
`trim()` alone is a snapshot and cannot authorize concurrent stream destruction.
The application must finish submitting uses before handing off a pointer,
including across host threads. The pool serializes handoffs of the same
block. It checks streams and submits dependencies outside the pool index
lock, so an unrelated block can be released and reused during a handoff.
If a handoff fails, the original producer and readers remain registered.

```cpp
MultiStreamMemoryPool pool(device);
auto* p = pool.allocate(bytes, producer);
// Submit writes on producer.
pool.record_use(p, reader);  // Submit reads on reader after this call.
pool.record_use(p, second);  // These two readers can overlap.
pool.acquire(p, producer);   // Join readers before writing again.
pool.release(p);             // No more submissions using p.
auto* next = pool.allocate(bytes, producer);
pool.release(next);
pool.trim();
```

The primary stream is recorded automatically. Additional readers depend
on the primary stream at first registration. Repeat registration does
nothing until an exclusive `acquire` starts a new set of uses. Do not write
while other readers may be active. Dependencies are inserted at handoff
and can include later work already submitted to those streams. Avoid
queuing work that itself needs the handoff to make progress.

An unpartitioned device Arena keeps up to two recently released spans for
serial reuse. Once checkouts overlap, it switches to a bounded set of 16
independently locked slots. An exact temporary allocation on the same stream
can reuse a slot without the spatial index lock. Raw and shared leases keep
the same ownership checks. Active capture and service-stream readiness
checks still use the full index. Slot collisions, larger requests, and
foreign-stream handoffs can reclaim the cached space through the index.
Adjacent slots can serve independent threads on the same stream. Any
indexed search, statistics snapshot, trim or stream retirement first
reconciles them under the index lock and coalesces free neighbours.
Sampling statistics on every operation can therefore reduce the benefit.
The slots never reserve additional device memory.

Arena and OnDemand releases update host bookkeeping. Same-stream reuse
without other users needs no event. A foreign stream uses a wait only if
the source is busy or readiness cannot be established. On Ascend a successful
stream query alone cannot prove visibility, so foreign handoffs use events.
Ascend rotates synchronization events within the owning context. A slot
is reusable only after the previous wait has been submitted successfully.
After the local index, an arena normally tries untouched or completed space
before migrating another stream's block. Choose `StreamReuse::AllowHandoff`
to prefer migration. With OnDemand, `LocalFirst` protects one idle block
per stream and aligned size when growth can be retried safely. Automatic
mode enables this protection on devices without reliable visibility queries.
When the backend cannot classify allocation failures, both policies prefer
an available idle block over speculative growth. Other errors propagate.
Explicit trim, recovery from out-of-memory and final destruction can wait.
Trim detaches idle blocks and skips handoffs in progress. The last owner
can release a block during a handoff without waiting for the SDK. The block
becomes available after the handoff finishes, even on failure. Releases
that become available during a trim may require a subsequent trim. If a
wait fails, retry trim after correcting the error. An unconfirmed final
wait retains storage to prevent premature frees.

Both pools report uncertain native releases via `free_diagnostics()`.
An error detected before calling the native free leaves the block available
for retry. Direct quarantines that allocation and retries its outstanding
dependencies on trim, stream retirement or cleanup. Drain all outstanding
Direct releases before retiring a stream. If the native free itself fails,
the SDK may already have consumed the address. It is never retried. Check
the cumulative `ambiguous_blocks`, `ambiguous_bytes` and `last_error`.
OnDemand trims continue reporting that uncertainty. Direct trims report
outstanding prerequisite failures and keep ambiguous frees in diagnostics.
These counters do not measure actual leaked memory.

Release raw blocks before pool destruction. For async work or graph capture,
call `auto owner = pool.allocate_shared(bytes, stream);` before recording,
pass `owner` to `Resources::hold`, and use `owner.get()` as the fixed address.
The last alias retires the block and may outlive the pool object. On NVIDIA
and Hygon, final cleanup can temporarily enter the pool's native context
when the driver provides context identity and stack operations. On other
backends, make the owning context usable on the cleanup thread. Never
manually release that pointer. Serialize capture transitions with pool
operations. Keep eager operations outside capture, including native capture
on backends without capture queries.

## Managed graphs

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
  No worker polls events for you. If enqueueing or recording the event fails,
  drain the queue before reusing resources. Never repeat a partial submission.
  The queue records any missing submission marker before accepting a new
  callback. A failed marker retry rejects that callback and keeps the
  original resources. A drain that encounters a query error still checks
  independent batches without blocking on the failed item.
  If destroying an event fails after completion was confirmed, each copy
  of its handle keeps reporting the error. The queue retires that entry,
  continues collecting completed work and reports the cleanup error before
  returning. A subsequent drain skips retired entries. If recording, querying
  or waiting fails, completion remains uncertain and the queue retains the
  affected resources. Destruction may quarantine them.

### Device readiness and resource reclamation

An event confirms device work through that checkpoint. A single observer
detaches the event and owners and publishes device readiness. It releases
both locks before dropping logical owners. Native handle cleanup follows
independently. During physical reclamation on another queue, observation
hands off SDK handles to the queue or graph instead of entering a potentially
blocking destructor. Polling and later submissions can advance this cleanup.
A concurrent copy can see readiness before cleanup. Once known, an event
destruction error is sticky for every copy. A deferred error can first surface
on a later collection. No observation retries a consumed native handle.

An imported owner can run arbitrary code on the observing thread.
Keep such deleters nonblocking. In particular, do not wait for later work
that needs the observing thread to proceed.

Only final teardown is deferred. Returning a block to a live pool still
happens at retirement. During observation, batch collection and graph
retirement the queue retains physical finalizers for device storage,
closed multi-stream pools and the last pin lease of a closed single-stream
pool. This includes shared owners of peer buffers. Keep every source
stream and context alive through reclamation. Each finalizer selects the
resource's device and, on NVIDIA, Hygon and Ascend when available, its saved
native context. The caller supplies usable contexts on other backends.

Once device work completes, a storage owner released on its matching
queue returns the slice to the shared Arena immediately. Other frameworks
can reuse it before drain, including for a different shape. Under Direct,
`Storage::allocate` can reclaim an exact-size allocation awaiting physical
cleanup on a queue with a matching device and verified native context.
An opaque owner that drops a peer device's block transfers it to deferred
cleanup on that device. It never enters the observing queue's reuse index.
The new allocation has a fresh identity and ownership control block. Unknown
contexts never match. Closed pools cannot be reused this way. Logical owners
and physical releases therefore need not have a one-to-one count.

Explicit drain and destruction run the queue's physical finalizers.
If physical release fails, drain reports the first error, number of failures
and affected bytes after processing the detached batch. Completion remains
ready. Later drains never retry an address that the SDK may have freed.
No background thread starts a synchronous free, which could block even
the destruction of an unrelated completed event inside the SDK. If
queue destruction must quarantine unconfirmed submissions, already
retired finalizers can still run independently.

Keep the queue, streams and contexts alive until all observers return.
Then drain the queue before destroying streams or contexts. A concurrent
drain may finish before an observer hands off its resources. Drain
to return idle memory to the SDK or relieve pressure from changing sizes
and closed pools. Drain processes device checkpoints and independent
owners before finishing physical reclamation. Do not make unrelated work wait for the
drain or queue destructor that must reclaim its resources. On a failed
wait, collection switches to polling, keeps the failed item and returns
the first error for retry without resubmission.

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

If physical reclamation currently prevents recording the missing marker,
`last_completion()` and `release_async()` can use an already confirmed idle
stream. If completion cannot be proved this way, they report
`graph checkpoint temporarily unavailable` and leave the graph intact.
Retry the observation or transfer after reclamation progresses. Do not
repeat the launch. Use `launch_async()` to place the marker at submission
when subsequent work on the stream depends on that checkpoint.

Before transfer, a graph collects deferred replay events when it needs
another checkpoint. At the per-graph limit on deferred handles,
independent of the destination queue's batch capacity,
creating another checkpoint can fail before replay. Retry after physical
reclamation makes progress. Transfer moves pending cleanup to the queue
and directs subsequent observations of older replays there too.
Dropping the last copy of an unobserved older replay follows the same
cleanup path. Keep the destination queue alive through these releases.

Waiting for replay alone leaves fixed inputs alive for future replays.
`release_async` consumes the graph and returns a completion for its final
use. Supply a queue on the same device, stream and generation. A completed
or unused graph can retire immediately. Otherwise the queue and completion
own its executable, graph and resources until completion is observed.
Polling checks for completed graphs even behind newer pending work. If
completion is confirmed but event destruction fails, retirement consumes
the graph and returns a completion reporting that error.
Both graph handles are closed once. The queue reports the first native
graph cleanup error during maintenance, polling or drain. This does not
invalidate a confirmed completion. A later drain never retries a consumed
handle.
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
