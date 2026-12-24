# Backends

InfiniRT can be built with CPU and one accelerator backend. The public runtime
API remains the same, while support for optional operations can differ by
backend.

## Backend Options

| Backend | CMake option | Notes |
| --- | --- | --- |
| CPU | `WITH_CPU` | Enabled by default when no backend option is set. |
| NVIDIA | `WITH_NVIDIA` | Requires CUDA toolkit. |
| Iluvatar | `WITH_ILUVATAR` | CUDA-compatible backend using clang with ivcore flags. |
| MetaX | `WITH_METAX` | Requires `MACA_PATH`. |
| Mars | `WITH_MARS` | Requires `HPCC_PATH`. |
| Moore | `WITH_MOORE` | Requires `MUSA_ROOT`, `MUSA_HOME`, or `MUSA_PATH`. |
| Hygon | `WITH_HYGON` | Requires DTK and a DTK CUDA toolkit. |
| Cambricon | `WITH_CAMBRICON` | Requires `NEUWARE_HOME`. |
| Ascend | `WITH_ASCEND` | Requires Ascend toolkit. |
| T-Head | `WITH_THEAD` | Requires T-Head toolkit. |
| Kunlun | `WITH_KUNLUN` | Set `KUNLUN_HOME` to the XPU SDK root with XRE and XTDK headers. |

Only one accelerator backend can be enabled at a time. CPU can be enabled
together with the selected accelerator backend.

## Runtime API Support

All enabled runtime backends provide the core device and memory entry points
needed by the dispatching runtime API. Optional operations may return an error
status on backends that do not support them.

All listed backends support host allocation. **Native async allocation**
describes the SDK's stream-ordered allocator. **Pool reuse** describes
InfiniRT ordering subsequent uses of an existing slice with stream events.
A pool can acquire a backing segment synchronously and still order reuse
across streams. Check `capabilities(device)` and each operation's status.

| Backend | Native async allocation | Pool reuse | Default device memory | Memory info | Device fence | Async copy / fill | Events | Graph capture |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CPU | No | Synchronous | Host | Linux procfs | Yes | No / No | Inline | No |
| NVIDIA | Device dependent | Yes | Arena | Yes | Yes | Yes / Yes | Yes | Yes |
| Iluvatar | Yes | Yes | Arena | Yes | Yes | Yes / Yes | Yes | Yes |
| MetaX | Device dependent | Yes | Arena | Yes | Yes | Yes / Yes | Yes | Yes |
| Mars | Yes | Yes | Arena | Yes | Yes | Yes / Yes | Yes | Yes |
| Moore | No | Yes | Arena | Yes | Yes | Yes / Yes | Yes | Yes |
| Hygon | Device dependent | Yes | Arena | Yes | Yes | Yes / Yes | Yes | Yes |
| Cambricon | Device dependent | With CNDrv | Arena with CNDrv | Yes | Yes | Yes / Yes | Yes | Yes |
| Ascend | No | Yes | Arena | Yes | Yes | Yes / Yes | Yes | Yes* |
| T-Head | Yes | Yes | Arena | Yes | Yes | Yes / Yes | Yes | Yes |
| Kunlun | No | Explicit streams | Direct | No | No | Yes / No | No timing | No |

The defaults assume a compatible SDK and no environment overrides. When
a required context query is unavailable, implicit allocations use Direct.
On Iluvatar, Mars, Moore and T-Head, all clients on one device must use
one compatible context. The runtime can size the Arena from `MemGetInfo`
on those backends. See [allocation identity and policy](api/backend_extensions.md#allocation-identity-and-policy).

Kunlun implements `MallocAsync` and `MemsetAsync` synchronously.
`FreeAsync` waits on the supplied stream. Join all users before calling
`Free` or dropping the last ordinary Storage owner. For explicit stream
pools, select OnDemand or supply an Arena capacity with zero reserve.

\* Ascend Graph capture and replay require the runtime `aclmdlRI*` symbols
(`aclmdlRICaptureBegin`, `aclmdlRICaptureGetInfo`, `aclmdlRICaptureEnd`,
`aclmdlRIExecuteAsync`, and `aclmdlRIDestroy`). The Graph replay test is
registered for Ascend builds and passes on CANN 9.0 with 910B hardware. On a
CANN installation without these symbols, the runtime reports Graph capture as
unsupported.

## Header Dependencies

Backend public wrappers may include vendor headers. For example, an NVIDIA
build may require CUDA headers to be available when compiling a downstream
consumer that includes `<infini/rt.h>`.
