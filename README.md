# InfiniRT

InfiniRT is the runtime library of the InfiniCore project. It provides the
public runtime entry for supported accelerator backends, starting with device
management and memory operations and growing with higher-level runtime
features.

The recommended public entry is:

```cpp
#include <infini/rt.h>
```

Full user documentation is available in [docs/README.md](docs/README.md).

## Build and Install

Configure, build, and install InfiniRT with CMake:

```bash
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=/path/to/infini-rt-prefix
cmake --build build -j
cmake --install build
```

`infini-rt-prefix` means the installation prefix used by CMake. After installation, headers and libraries are placed under this prefix, for example:

```text
/path/to/infini-rt-prefix/include
/path/to/infini-rt-prefix/lib
```

On Linux, [worker affinity](docs/worker-affinity.md) defaults to automatic
CPU placement on the first successful accelerator `runtime::SetDevice` call
per thread. Launch applications normally. Set `INFINIRT_CPU_AFFINITY=inherit`
before startup to keep the scheduler's placement.

## Build Options

Common options include:

```bash
-DWITH_CPU=ON
-DWITH_NVIDIA=ON
-DINFINI_RT_BUILD_TESTING=ON
```

For ordinary allocations use `runtime::Malloc` and `runtime::Free`.
The runtime selects the default strategy and initializes the pool when needed.
See [内存分配入门](docs/memory-quickstart.md) and
[MemoryManager](docs/api/managed.md#sharing-memory-across-frameworks) for
stream-bound workspaces and shared tensors.
The optional `legacy/` directory provides the `ReusableMemoryPool` header
and ABI in the same shared library. The adapter is enabled by default when
present. Use `-DINFINI_RT_BUILD_LEGACY=OFF` or omit that directory to build
the core alone. Use a fresh install prefix to avoid stale headers. CMake
consumers can check `InfiniRT_WITH_LEGACY` after `find_package(InfiniRT)`.

Example CPU build:

```bash
cmake -S . -B build \
  -DCMAKE_INSTALL_PREFIX=/path/to/infini-rt-prefix \
  -DWITH_CPU=ON \
  -DINFINI_RT_BUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build
```

Example NVIDIA build:

```bash
cmake -S . -B build \
  -DCMAKE_INSTALL_PREFIX=/path/to/infini-rt-prefix \
  -DWITH_NVIDIA=ON \
  -DINFINI_RT_BUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build
```

## Basic Usage

```cpp
#include <infini/rt.h>

namespace rt = infini::rt::runtime;

int main() {
  if (rt::SetDevice(0) != rt::kSuccess) return 1;
  float* p = nullptr;
  const auto bytes = 1024 * sizeof(float);
  if (rt::Malloc(&p, bytes) != rt::kSuccess) return 2;

  auto status = rt::Memset(p, 0, bytes);
  auto released = rt::Free(p);
  return status == rt::kSuccess && released == rt::kSuccess ? 0 : 3;
}
```

The CUDA Runtime API-aligned layer lives under `infini::rt::runtime`. The
top-level `infini::rt::set_runtime_device_type` and
`infini::rt::runtime_device_type` APIs select which enabled backend receives
those runtime calls. A GPU backend is selected initially when one is enabled;
otherwise CPU is selected.

```cpp
constexpr std::size_t size = 1024;
void* ptr = nullptr;

infini::rt::set_runtime_device_type(infini::rt::Device::Type::kCpu);
infini::rt::runtime::Malloc(&ptr, size);
infini::rt::runtime::Free(ptr);

infini::rt::set_runtime_device_type(infini::rt::Device::Type::kNvidia);
infini::rt::runtime::Malloc(&ptr, size);
infini::rt::runtime::Free(ptr);
```

Use `infini::rt::runtime::Runtime<infini::rt::Device::Type::kCpu>` when CPU
runtime calls are needed explicitly in a build that also enables an accelerator
backend.

## Using Installed InfiniRT From Another Project

Downstream projects should consume the installed CMake package instead of
depending on the InfiniRT source tree:

```cmake
find_package(InfiniRT 0.1 CONFIG REQUIRED)

add_executable(app main.cc)
target_link_libraries(app PRIVATE InfiniRT::infinirt)
```

Point CMake at the installation prefix when configuring the consumer:

```bash
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH=/path/to/infini-rt-prefix
cmake --build build -j
```

The imported target provides the installed include directory, library, C++17
requirement, and required backend link dependencies. `InfiniRT_ENABLED_BACKENDS`
and the `InfiniRT_WITH_<BACKEND>` variables report the backends compiled into
the installed library.

See [examples/consumer_cmake](examples/consumer_cmake) for a minimal CMake
consumer project.

## Tests

Enable C++ tests with:

```bash
-DINFINI_RT_BUILD_TESTING=ON
```

Then run:

```bash
ctest --test-dir build --output-on-failure
```

## Formatting

C++ code should be formatted with `clang-format`.

Python scripts should be checked and formatted with Ruff:

```bash
ruff format --check .
ruff check .
```

## Contributing

Please follow [CONTRIBUTING.md](CONTRIBUTING.md) for code style, commit
conventions, PR workflow, development commands, and troubleshooting.
