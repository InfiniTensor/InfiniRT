# Memory, stream, event and graph backend capabilities

Use `infini::rt::capabilities(device)` for the original device-level checks.
After selecting a device, call `infini::rt::runtime::GetExtensionCapabilities()`
for the finer-grained flags. This separate query preserves the size and layout
of the existing public capability and graph-context structures. Check the
actual return status on every call. Device selection, SDK version, operation
type and stream capture mode all affect availability.

On Iluvatar, Mars, Moore and T-Head the extension query reports host
allocation and native event creation flags. Iluvatar, Mars and T-Head
also expose stream-ordered allocation. These four backends implement the
raw graph API without a capture-state query. CPU and Kunlun support host
allocation but ignore event creation flags. A false flag means that the
corresponding feature is unavailable through this wrapper. Check the
device-level `status` for errors when probing device attributes.

| Operation | MetaX C500 MACA 3.5 | MLU590 CNRT 7.7 | Ascend 910B2C CANN 9.1 | Hygon DTK 26.04 |
| --- | --- | --- | --- | --- |
| Priority range, explicit creation and readback | +1 to -1 | 7 to 0 | 7 to 0 | +1 to -1 |
| Stream completion, ID, capture state and thread error queries | Yes | Yes | Yes | Yes |
| Active context and stream owner comparison | Both | Both with CNDrv | Active only | Both with driver |
| Host allocation | Yes | Yes | Yes | Yes |
| Native stream-ordered allocation | Device pool | Device pool | Unsupported | Device pool |
| Create event with native flags, timing and cross-stream wait | Yes | Yes | Yes | Yes |
| External record/wait nodes with nonzero flags | Yes | Yes | Unsupported | Yes |
| Capture, instantiate, replay and destroy | Yes | Yes | Yes | Yes |
| Replace compatible executable graph | Yes | Yes | Unsupported | Yes |
| Begin/end task groups and update a captured task | Unsupported | Unsupported | Supported tasks | Unsupported |

The table describes the tested configurations. It makes no claim about
an untested SDK or a different board. In particular, the experimental CANN
pool calls returned 207000 on 910B2C. Ascend can still use stream-ordered
pool slices backed by synchronous SDK allocations. The other backends in
the table expose whole-graph updates, which have different semantics from
updating a group of captured tasks.

## Allocation identity and policy

The [backend table](../backends.md#runtime-api-support) distinguishes SDK
allocation from pool reuse. The `async_allocation` flag reports the SDK
capability. It does not predict whether a pooled `MallocAsync` will succeed.

An accelerator Arena normally uses the device and current native context
as its key. A driver with only a current-context query leaves stream
ownership checks to the caller. On Iluvatar, Mars, Moore, T-Head and
Kunlun, allocation identity is the device type and ordinal. Use one
compatible context per device across every thread, plugin and borrowed
stream sharing this runtime. This convention gives no additional guarantee
about `CurrentGraphContext` or graph capture. A failed context query on a
context-aware backend cannot switch an existing allocation to a device key.

On accelerators, implicit raw, Storage, Legacy and multi-stream allocations
share a policy.
The default accelerator Arena needs a stable identity, a device-wide wait
for synchronous raw frees and a memory query for automatic sizing.
When a capability is absent the default is Direct. Explicitly selecting
`INFINIRT_MEMORY_POLICY=arena` or `on_demand` requires a device-wide wait
even with `INFINIRT_ARENA_BYTES` set. If the chosen allocator fails,
the raw API preserves the SDK error and keeps the selected policy.

An explicitly constructed stream pool can use a narrower wait when callers
account for every user. On Kunlun, pass `MemoryPoolPolicy::OnDemand` or use
`MemoryPoolOptions` with a positive `capacity_bytes` and zero `reserve_bytes`.
See [choosing an allocation policy](managed.md#choosing-an-allocation-policy)
for stream ownership and the shared budget.

### Adding an accelerator backend

After registering the device and generated headers, declare the memory
contract in the backend's `Runtime` specialization.

1. Prefer an active-context query and, where available, a stream-owner
   query. Wire these into `MemorySupport`, `AllocationContext` and the
   extension queries in `src/extensions.cc`. Set `kDeviceScopedAllocations`
   only when allocations on the device can share one address space under
   the single-context contract. A missing driver symbol alone is insufficient.
2. Set `kDeviceSynchronizeSupported` or `kMemoryInfoSupported` to false
   when the corresponding SDK operation is unavailable. A default-stream
   wait cannot implement a device fence. Set `kUnsupportedMemoryPolicy`
   to the SDK's unsupported status where available. Report native async
   allocation separately through `GetExtensionCapabilities`.
3. Keep physical allocation and release paired. Optional
   `LinearAllocationGranularity` and `MallocLinear` hooks apply to automatic
   reservations and must preserve compatibility with native free. Enable
   allocation retries only when the backend can attribute an out-of-memory
   error to the current request.
4. Run `test_memory_defaults` in the new build. It exercises raw allocation,
   Legacy, Storage, a second pool and shutdown with no policy settings.
   Verify the SDK's stream ordering and failure behavior separately on
   hardware, including unsupported operations and non-memory errors.

## Streams and events

- Priority values are native. `DeviceGetStreamPriorityRange` returns least
  and greatest priority in that order. `StreamCreateWithPriority` checks
  the requested value against that range before calling the SDK. When
  `stream_priority_readback` is true it also checks the actual value via
  `StreamGetPriority`. On 910B2C with CANN 8.2.RC1, range and creation work
  but the SDK lacks the getter. The readback flag is false and the query
  fails without modifying the output. CANN 9.1 supports all three calls.
  Use `StreamCreate` for a vendor's default. For example, CNRT's ordinary
  queue has priority 4 and explicit 0 selects its highest priority.
- Use `IsEventNotReady` to distinguish an incomplete `StreamQuery` or
  `EventQuery` from failure. `PeekAtLastError` observes the thread's SDK
  error and `GetLastError` consumes it. Check each call immediately because
  a later successful SDK call can change this diagnostic state.
- `EventCreateWithFlags`, `EventRecordWithFlags` and `StreamWaitEvent` accept
  backend-specific flags. Zero selects the ordinary operation. Nonzero
  values have different meanings across SDKs, and external events can
  require active graph capture. Do not reuse numeric flags across vendors.
  Record both timing events on an ordered path, wait for completion and
  read `EventElapsedTime` in milliseconds. Do not time a disabled event.
- A cross-device event wait orders work only. It does not grant access to
  another device's memory. Pair all producer and consumer dependencies
  explicitly before ending a multi-stream capture.

On DTK 26.04, concurrent graph replay can expose the previous iteration's
data even on a stream with no prior event wait. InfiniRT closes a batch of
launches on an explicit stream by recording a trailing device event before
observing completion, destroying the stream or starting a new capture.
A device synchronization marks pending nonblocking streams individually
in the active context. The legacy default stream only orders blocking
streams, including for synchronous copies to the host. Repeated polls
without new work on the same path do not keep adding markers.

On Hygon, the replay batches, retry records and driver lookup live in
`libinfinirt.so`. Link all plugins to the same library instance. Rebuild
plugins that inlined an earlier Hygon backend template to use this shared
state. Existing consumers of the master dispatch API can replace the
library without rebuilding. Copies of the Hygon template's `EventRecord`
and `StreamWaitEvent` retain their default stream and flags, respectively.

The optional driver library is resolved at runtime. If stream
ownership cannot be verified or context push/pop is unavailable, InfiniRT
records the marker at launch. Special stream handles also use this path.
These markers do not require a host wait. Launch can return an error after
submission if a subsequent marker operation fails. Keep the stream live and
retry synchronization through InfiniRT, or record and wait for an InfiniRT
event outside capture on that stream. Use the original device and context
and the original thread for a per-thread default stream. The runtime reserves
recovery storage before submission. It can retry the marker without launching
the graph again. Do not replay the work as a retry. If the batch table
cannot be allocated, no graph is submitted. Later initialization attempts
can succeed once host memory is available.

Retries on default, legacy and per-thread default streams also match the
original native context. An empty driver stack and the explicitly pushed
primary context on that device identify the same context. If driver
queries are missing, InfiniRT tries to resolve primary context functions
through DTK's `cudaGetDriverEntryPoint` for batching and recovery. If neither
route can establish a stable identity, special-stream launches fail before
submission. Explicit streams use an immediate marker and match retries by
device and live stream handle in this case. A device sync from
another thread in the same context returns `cudaErrorNotReady` while a
per-thread default stream needs a retry on its submitting thread.

For a tracked explicit stream, synchronization, query and destruction can
run with another device current. InfiniRT records the marker in the stream's
context and restores the caller's context and runtime device. If marker
recording fails, retry the completion operation without relaunching the
graph. Device and default-stream operations skip batch locks when no
device mask matches. Only a successful event record outside capture closes
a batch or retires a matching retry. If an event wait joins the stream to
another capture, finish the capture before observing earlier replays.
An internal marker that cannot verify capture state leaves the work pending.
Default-stream synchronization and synchronous host reads skip nonblocking
streams even when a marker needs a retry. Retry on the affected stream or
use device synchronization in the original context.

Use InfiniRT for launch, completion observation and stream destruction.
Direct SDK synchronization bypasses these safeguards. For an SDK-owned
stream, synchronize through InfiniRT or record and wait for an InfiniRT
event before returning it to its owner. For compatibility with existing
callers, the DTK 26.04 device sweep discards a stream whose driver context
lookup reports an invalid handle. This behavior depends on DTK's diagnostic
for a retired handle. Serialize submission, observation and destruction,
including SDK destruction concurrent with a device or default-stream sweep.

## Backend contracts for managed operations

Declare static guarantees on the backend's `Runtime` specialization.
Keep device-dependent queries in that adapter. The public capability
structs and managed call signatures do not need to change for these rules.

| Backend contract | How the runtime uses it |
| --- | --- |
| `SupportsStreamQuery()` and `kStreamQueryIsFence` | Only skip a dependency when a supported query guarantees visibility. An unsealed batch uses a probe that cannot submit a new graph marker during reclamation. |
| `kDependencyEventSlots` and `kDependencyEventFlags` | Enable recycling only if the submitted wait snapshots the record. With zero slots, each dependency gets a fresh event. A flags value of zero selects ordinary event creation. |
| `SupportsGraphCapture()` and `kGraphRequiresContext` | Graph backends can override capture availability for optional SDK symbols. A backend requiring native context validation rejects capture when ownership cannot be verified. |
| `IsUnboundDevice` and `BindCleanupContext` | Classify the initial worker state separately from selection errors. Bind the allocation's context before native cleanup where required. |
| `PreferredAllocationGranularity` and `LinearAllocationGranularity` | Keep the slice placement hint separate from the backing allocation's page size. The default is no hint. |

A backend that cannot establish cross-stream visibility should retain
the default conservative query behavior. Test a pending producer, multiple
readers, a subsequent writer and cleanup after failed graph submission.
Keep compatibility checks for specific SDK versions next to the native
operation, outside per-allocation policy selection.

## Capture, updates and recovery

### MetaX allocation safety

A C500 installation with MACA 3.5.3.18 and KMD 3.6.11 returned overlapping
live ranges from `mcMallocAsync` after fragmentation. The version query
reports only `3050` on that stack. InfiniRT conservatively covers this
version, nonpositive versions and failed queries. The MetaX backend caches
this decision for the process lifetime. In these cases both Arena and Direct
use synchronous `mcMalloc` and `mcFree` for physical allocations. The pool
still enforces stream ordering for all allocation entry points.

The standalone `metax_allocation_repro` target reproduces the vendor layout
without InfiniOps. Its `sync` and `async` modes call MACA directly, while
`rt` uses the default shared Arena and `rt-direct` selects the explicit Direct
policy. It must be run on an idle C500 in a fresh process. A
diagnostic build with `-DINFINI_RT_CHECK_ALLOCATIONS=ON` records live physical
ranges and aborts before use if two successful InfiniRT reservations overlap.
The audit never treats slices within one Arena as separate physical ranges.

On MetaX C500 with MACA 3.5.3, complete outstanding default-stream
initialization before starting capture on another stream. In particular,
synchronize after initializing graph buffers with `Memset`. A pending memset
can lead to an illegal address or incorrect data on D2D replay, including
with direct SDK calls. Waiting after replay does not prevent this failure.
InfiniRT does not insert a device-wide barrier into `StreamBeginCapture`.

- `StreamGetCaptureState` distinguishes Detached, Active, Invalidated and
  Unknown. Ordinary completion queues reject submission, polling and drain
  during capture. Preallocate pool storage before capture. Retain all
  captured buffers for the graph's lifetime.
- `StreamEndCaptureChecked` preserves the end status. On error it queries
  the actual state separately. A detached stream may have produced no
  valid graph. A failed end with active, invalidated or unknown state
  requires backend-specific cleanup. Do not replay a failed graph or
  assume retrying the end operation is sufficient. DTK can retain the
  invalidated state after status 901. Managed capture quarantines resources
  when safe release cannot be established.
- `CurrentGraphContext` reports Native only after matching the stream
  owner to the active context. Ascend reports Current because it exposes
  the active context without a reliable owner query. On Cambricon the
  optional CNDrv header and driver symbols determine whether both, only
  the active context, or neither can be queried. Keep the stream and
  context alive. Increment the execution generation on replacement, even
  when the SDK returns the same handle and ID. The managed graph also
  checks the recorded stream ID and context when available.
- `GraphExecUpdate` accepts a compatible graph and checks the native update
  result. Use the raw graph API and ensure previous launches are complete
  before changing a graph or retiring its resources. For Ascend use
  `GraphTaskGroupBegin` and `GraphTaskGroupEnd` during capture, then
  `GraphTaskUpdateBegin` and `GraphTaskUpdateEnd` around the replacement
  task. Support depends on the operation. The regression exercises ACLNN
  Neg and verifies replay after changing the input address.

## Verification

Configure one backend with `INFINI_RT_BUILD_TESTING=ON`. Run
`ctest --test-dir build --output-on-failure`. The common
`test_extensions` and per-backend extension tests supplement the native
runtime, graph, dispatch and installed-consumer suites. Use two visible
devices for peer tests and install ACLNN headers and libraries for the
Ascend task-update test. The tests report when the headers or library
are missing. If the ACLNN library is installed but its Neg kernel package
is absent, configure a 910B build with
`-DINFINI_RT_TEST_ASCENDC_ARCH=dav-c220` and the CANN compiler environment
loaded. This compiles a single-block AscendC Neg kernel for the test only.
Both paths check all 4,096 outputs before and after replacing the input.
Neither path falls back to the other after a failed launch.
