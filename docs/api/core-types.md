# Core Types

Core types are available through:

```cpp
#include <infini/rt.h>
```

## Device

`infini::rt::Device` identifies a backend type and an index.

```cpp
infini::rt::Device device{infini::rt::Device::Type::kCpu, 0};
auto type = device.type();
auto index = device.index();
```

Known device types include:

- `Device::Type::kCpu`
- `Device::Type::kNvidia`
- `Device::Type::kIluvatar`
- `Device::Type::kMetax`
- `Device::Type::kMars`
- `Device::Type::kMoore`
- `Device::Type::kHygon`
- `Device::Type::kCambricon`
- `Device::Type::kAscend`

## DataType

`infini::rt::DataType` describes tensor element types.

Supported values include signed integers, unsigned integers, reduced precision
floating point, and standard floating point types:

- `kInt8`, `kInt16`, `kInt32`, `kInt64`
- `kUInt8`, `kUInt16`, `kUInt32`, `kUInt64`
- `kFloat16`, `kBFloat16`, `kFloat32`, `kFloat64`

## TensorView

`infini::rt::TensorView` is a non-owning description of tensor memory that owns
its shape and stride metadata.

```cpp
std::vector<float> data(16);

infini::rt::TensorView tensor{
    data.data(),
    std::vector<std::size_t>{4, 4},
    infini::rt::DataType::kFloat32,
    infini::rt::Device{infini::rt::Device::Type::kCpu, 0},
    std::vector<std::ptrdiff_t>{4, 1}};

auto elements = tensor.numel();
auto bytes_per_element = tensor.element_size();
auto contiguous = tensor.IsContiguous();
```

`TensorView` stores:

- data pointer
- shape
- data type
- device
- strides

It does not own the tensor data it references. Shape and strides are stored
inline for ranks 0 through 8; rank 9 and above use owned heap fallback storage.
Construction from `std::vector` and other compatible contiguous ranges remains
supported.

On an lvalue `TensorView`, `shape()` and `strides()` return lightweight
contiguous views by value. Those views borrow metadata from the `TensorView` and
must not outlive it. Calling the accessors on an rvalue returns owning metadata
so a view cannot dangle from a temporary.

Borrow managed tensors as `const TensorView& v = tensor.view();` from a named
owner. Implicit conversion from a managed Tensor or temporary TensorLike is
disabled. An external TensorLike lvalue must expose a mutable pointer through
its const accessor. Never cast away const to satisfy this requirement.
Descriptors are trusted, non-owning metadata. Copying them neither extends
the allocation lifetime nor enforces the owner's read-only policy.

`T()` accepts matrices only. Use `Tensor::transpose(a, b)` for arbitrary axes.
`ToString()` formats metadata on every device and never reads the payload.
Use `size_at` and `stride_at` for untrusted axes. The fast `size` and
`stride` accessors require a valid axis and matching metadata. Indexing
with `operator[]` checks the leading index and offset arithmetic. Only the
managed Tensor layer checks layout bounds against actual storage capacity.
