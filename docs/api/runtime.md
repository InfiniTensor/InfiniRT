# Runtime API

See [Physical tensors and execution](managed.md) for optional ownership, async retention and graph capture.

The runtime API is exposed through:

```cpp
#include <infini/rt.h>
```

Runtime functions live in `infini::rt::runtime`.

## Backend Selection

The top-level functions select which enabled backend receives
`infini::rt::runtime` calls:

```cpp
infini::rt::set_runtime_device_type(infini::rt::Device::Type::kCpu);
auto current = infini::rt::runtime_device_type();
```

The selected backend is thread-local. A GPU backend is selected initially when
one is enabled; otherwise CPU is selected.

Use the dispatching API for ordinary code:

```cpp
namespace rt = infini::rt::runtime;

infini::rt::set_runtime_device_type(infini::rt::Device::Type::kCpu);

void* ptr = nullptr;
rt::Malloc(&ptr, 1024);
rt::Free(ptr);
```

## Worker placement

`runtime::SetDevice` preserves CPU affinity by default. On Linux, set
`INFINIRT_CPU_AFFINITY=auto` before launch to request placement on the
first successful accelerator selection per thread. See [worker affinity](../worker-affinity.md)
for thread inheritance and multi-device behavior.

## CUDA Runtime API Alignment

The `infini::rt::runtime` namespace follows CUDA Runtime API naming, call
shapes, return-status conventions, and handle-oriented stream/event usage where
practical. Backend implementations translate those calls to the enabled runtime
backend, while unsupported operations return a non-success status without
changing the API shape. The signatures below are therefore listed without
per-function explanations; for CUDA-like operations, use the corresponding CUDA
Runtime API behavior as the baseline unless a backend support note says
otherwise.

## Runtime Status and Types

```cpp
runtime::Error
runtime::Stream
runtime::Event
runtime::Graph
runtime::GraphExec
runtime::StreamCaptureMode
runtime::MemcpyKind
runtime::kSuccess
runtime::kMemcpyHostToHost
runtime::kMemcpyHostToDevice
runtime::kMemcpyDeviceToHost
runtime::kMemcpyDeviceToDevice
```

`StreamCaptureMode` supports the same capture scopes used by CUDA-style stream
capture:

```cpp
runtime::StreamCaptureMode::kStreamCaptureModeGlobal
runtime::StreamCaptureMode::kStreamCaptureModeThreadLocal
runtime::StreamCaptureMode::kStreamCaptureModeRelaxed
```

## Device Functions

```cpp
runtime::Error SetDevice(int device);
runtime::Error GetDevice(int* device);
runtime::Error GetDeviceCount(int* count);
runtime::Error DeviceSynchronize();
```

## Memory Functions

Start with [the memory quickstart](../memory-quickstart.md).
`Malloc` and `MallocAsync` also accept writable typed output pointers such
as `float**` through `<infini/rt.h>`. Sizes are always in bytes. These C++17
overloads forward to the original `void**` functions. The pointer type alone
does not change alignment, perform construction or initialize memory.

```cpp
runtime::Error Malloc(void** ptr, std::size_t size);
runtime::Error MallocHost(void** ptr, std::size_t size);
runtime::Error MallocAsync(void** ptr, std::size_t size, runtime::Stream stream);
runtime::Error Free(void* ptr);
runtime::Error FreeHost(void* ptr);
runtime::Error ReleaseMemoryPool();
runtime::Error FreeAsync(void* ptr, runtime::Stream stream);
runtime::Error MemGetInfo(std::size_t* free, std::size_t* total);
runtime::Error Memcpy(void* dst, const void* src, std::size_t count,
                      runtime::MemcpyKind kind);
runtime::Error MemcpyAsync(void* dst, const void* src, std::size_t count,
                           runtime::MemcpyKind kind, runtime::Stream stream);
runtime::Error Memset(void* ptr, int value, std::size_t count);
runtime::Error MemsetAsync(void* ptr, int value, std::size_t count,
                           runtime::Stream stream);
```

Device allocations use the [shared Arena](managed.md#choosing-an-allocation-policy)
by default when the backend can identify the allocation domain, report
memory capacity and fence all users. See [backend requirements](../backends.md)
for the native fallback. `MemGetInfo` reports SDK free memory, which excludes the entire
reservation. Use `MultiStreamMemoryPool(device).stats()` to inspect free
space inside an existing Arena. Return pointers through the API that
allocated them, on the same device and native context. Never pass a slice
to the vendor's free function.

`Malloc` returns ready storage. `Free` synchronizes the device because a raw
pointer carries no record of its users. `MallocAsync` orders reuse on the
supplied stream. Join all other users onto the release stream before calling
`FreeAsync`. The pool transfers the dependency to its own stream before
returning the slice. These operations work on pooled backends with stream
ordering even when the SDK has no native asynchronous allocator. Native
capability flags still describe the SDK. Keep raw allocation and release
outside graph capture. Use prewarmed Legacy pin leases for captured addresses.
Finish the first allocation on every participating device before any worker
starts capture. A cold Arena needs a native reservation, which some SDKs
(including DTK) reject even during thread-local capture on another device.

The runtime keeps a client between raw calls so that returning the last
pointer does not trigger another reservation on the next allocation.
Finish queued work, release all pointers and call `ReleaseMemoryPool()`
before tearing down a user context. This explicit maintenance point first
retries Storage cleanup that failed before a native free was attempted.
It can synchronize the device. A busy client prevents detachment but does
not undo successful retries. Neither an ordinary allocation nor draining
an unrelated queue retries these records. Other pool
handles and graph leases retain the reservation until their last release.
Release those owners before destroying their context as well.

Not every backend supports every optional operation. Unsupported operations
return a non-success status. See [Backends](../backends.md).

## Stream and Event Functions

```cpp
runtime::Error StreamCreate(runtime::Stream* stream);
runtime::Error StreamDestroy(runtime::Stream stream);
runtime::Error StreamSynchronize(runtime::Stream stream);
runtime::Error StreamWaitEvent(runtime::Stream stream, runtime::Event event,
                               unsigned int flags);
runtime::Error EventCreate(runtime::Event* event);
runtime::Error EventCreateWithFlags(runtime::Event* event, unsigned int flags);
runtime::Error EventRecord(runtime::Event event, runtime::Stream stream);
runtime::Error EventQuery(runtime::Event event);
runtime::Error EventSynchronize(runtime::Event event);
runtime::Error EventDestroy(runtime::Event event);
runtime::Error EventElapsedTime(float* ms, runtime::Event start,
                                runtime::Event end);
```

## Graph Capture and Replay Functions

When the configured build includes a graph-capable backend, the generated
runtime API also includes graph capture and replay entry points.

The graph API captures stream work into a reusable `Graph`, instantiates it as a
launchable `GraphExec`, and replays it on a stream:

```cpp
runtime::Error StreamBeginCapture(runtime::Stream stream,
                                  runtime::StreamCaptureMode mode);
runtime::Error StreamEndCapture(runtime::Stream stream, runtime::Graph* graph);
runtime::Error GraphDestroy(runtime::Graph graph);
runtime::Error GraphInstantiate(runtime::GraphExec* graph_exec,
                                runtime::Graph graph);
runtime::Error GraphExecDestroy(runtime::GraphExec graph_exec);
runtime::Error GraphLaunch(runtime::GraphExec graph_exec,
                           runtime::Stream stream);
```

Use the same stream for `StreamBeginCapture` and `StreamEndCapture`. Operations
issued to that stream between the two calls become part of the captured graph.
After `GraphInstantiate` succeeds, the executable graph can be launched multiple
times while inputs and outputs remain at the recorded addresses.

```cpp
namespace rt = infini::rt::runtime;

rt::Stream stream = nullptr;
rt::Graph graph = nullptr;
rt::GraphExec graph_exec = nullptr;

rt::StreamCreate(&stream);

rt::StreamBeginCapture(
    stream, rt::StreamCaptureMode::kStreamCaptureModeRelaxed);
rt::MemcpyAsync(dst, src, count, rt::kMemcpyDeviceToDevice, stream);
rt::StreamEndCapture(stream, &graph);

rt::GraphInstantiate(&graph_exec, graph);
rt::GraphLaunch(graph_exec, stream);
rt::StreamSynchronize(stream);

rt::GraphExecDestroy(graph_exec);
rt::GraphDestroy(graph);
rt::StreamDestroy(stream);
```

Backends that do not support graph capture return a non-success status for the
graph entry points when those functions are present in the configured public
header. See [Backends](../backends.md) for current support.

## Multi-Stream Memory Pool

`<infini/rt/multistream_memory_pool.h>` provides `MultiStreamMemoryPool` for
eager execution. The first default accelerator Arena targets 90% of total
device memory, capped at 95% of currently free memory.
Other default handles share it within the same process, library and context. Use [allocation options](managed.md#choosing-an-allocation-policy)
to set a budget or select direct SDK allocation. An arena slice can be reused
immediately on its original stream after the last dependent use is ordered. Register readers with `record_use` before their first use and call
`acquire` before writing again. Cross-stream handoffs wait on the device only
for outstanding dependencies when the backend can reliably confirm memory visibility.
Ascend uses events for all foreign handoffs.
See [stream-ordered reuse](managed.md#stream-ordered-reuse) for ownership,
capture and synchronization rules.

## Backend-Specific Runtime Templates

Backend runtime specializations are available as implementation-facing headers,
for example:

```cpp
#include <infini/rt/cpu/runtime_.h>
```

These headers are useful for backend tests and low-level integrations, but
ordinary consumers should prefer the dispatching API from `<infini/rt.h>`.
