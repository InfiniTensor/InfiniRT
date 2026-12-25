# Compatibility

This page defines the intended documentation and compatibility boundary for
InfiniRT consumers.

## Stable User Entry

Use:

```cpp
#include <infini/rt.h>
```

The stable user-facing surface is:

- `infini::rt::Device`
- `infini::rt::DataType`
- `infini::rt::TensorView`
- `infini::rt::set_runtime_device_type`
- `infini::rt::runtime_device_type`
- `infini::rt::runtime` types, dispatching functions, and constants documented in
  [Runtime API](api/runtime.md)

## Managed C++ integration

Use `<infini/rt/memory_manager.h>` for bound memory clients and managed
Tensor creation, `<infini/rt/tensor.h>` for views with a retained Storage,
and `<infini/rt/execution.h>` for queues, completion and graph ownership.
These opt-in headers are the recommended integration surface for new
consumers. See [managed execution](api/managed.md) and the
[InfiniOps guide](infiniops-handoff.md). Keep the application and its
providers on one matching runtime build. The legacy adapter is optional.
Build with `INFINI_RT_BUILD_LEGACY=OFF` to verify independence.

When migrating from the initial managed Tensor implementation, rebuild all
consumers to pick up the inline borrowing checks. Replace implicit
`TensorView v = tensor` with `const TensorView& v = tensor.view()` on a named
owner. Temporary TensorLike objects and const-only storage pointers are no
longer accepted by the converting constructor. Matrix-only `T()` rejects
other ranks. `ToString()` prints metadata without reading device data.
Taking a pointer to an overloaded member such as `Tensor::data` now
requires an explicit function type. This also applies to `runtime::Malloc`
and `runtime::MallocAsync` after the addition of typed C++ overloads.
Existing `void**` call sites and binary entry points remain valid.
Rebuild consumers to pick up the inline Ascend DeviceGuard handling for
a thread that has no previous ACL device context.

`header_abi` and `library_abi()` check only selected sizes, alignments and the
default backend. They do not verify compiler flags, the standard library
ABI or the complete managed object layout. An old executable passing a
library swap test does not establish a permanent C++ ABI guarantee.

Borrowing from a temporary Storage is now a compile error. Keep the
Storage in a named variable for the entire use. Tensor assignment only
changes the handle. Borrowed views must be reacquired after rebinding.
The existing descriptor representation and allocation entry points are
unchanged.

## Managed source API level 2

The supported integration path uses Tensor, Storage, MemoryManager,
MemoryClient, ExecutionContext, CompletionQueue and CapturedGraph where
available. Use the CMake variable `InfiniRT_MANAGED_API_LEVEL` to require
the bound copy and context helpers. Explicit pool internals and provider
extensions require testing against the selected backend. Existing raw
entry points and explicit allocator/stream overloads remain available.
Prefer inferred overloads on bound clients. Disambiguate pointer-to-member
expressions that refer to an overloaded method.

Installed CMake packages also report `InfiniRT_SOURCE_REVISION`,
`InfiniRT_CXX_COMPILER_ID`, `InfiniRT_CXX_COMPILER_VERSION`,
`InfiniRT_GLIBCXX_USE_CXX11_ABI` (0, 1 or unknown), and
`InfiniRT_POINTER_BYTES`. Archive builds may set
`-DINFINI_RT_SOURCE_REVISION=<id>`. A local Git revision describes the
checkout at configure time. Reconfigure from a clean checkout for releases.
A dirty or unknown source identifier is insufficient for a product pin.
Record the installed runtime digest and actual SDK version separately.
The managed level indicates source features only. It does not promise
binary compatibility or automatic acceptance by a pinned provider profile.

Changes to an existing supported call should first ship a replacement and
a migration example. Mark the old spelling deprecated for a release before
removal. Keep the compatibility layer optional and exercise both build
modes with an independent installed consumer.

## Implementation-Facing Headers

Installed headers under `infini/rt/detail/*` are generated to support the public
entry header. They are not intended as direct user includes.

Backend wrapper headers such as `infini/rt/cpu/runtime_.h` expose
backend-specific `runtime::Runtime<Device::Type::...>` specializations. They are
useful for backend tests and advanced integrations, but ordinary consumers
should prefer `<infini/rt.h>`.

## Generated Headers

Generated public headers depend on the backend options used during CMake
configuration. A consumer should compile against the installed prefix produced
by the same configured build.

## ABI Notes

InfiniRT currently exposes a C++ API. Consumers should treat the installed
headers and `libinfinirt.so` as a matching pair from the same build or release.

`TensorView::Shape` and `TensorView::Strides` are concrete vector-like C++
aliases using inline capacity 8. `TensorView` stores ranks 0 through 8 inline
and uses owned heap fallback at rank 9 and above. This representation changes
`TensorView` layout and is an API/ABI compatibility break from the previous
`std::vector` aliases. Consumers must rebuild after this alias or layout change
and must not mix headers and libraries from different builds.

Existing construction from `std::vector` remains supported, but code that
requires the exact `std::vector` alias must adapt. On lvalues, `shape()` and
`strides()` now return typed borrowed contiguous views by value; callers that
need ownership should explicitly materialize `TensorView::Shape` or
`TensorView::Strides`. The owning aliases support the common
`Strides(count, value)` construction used by downstream metadata code.

