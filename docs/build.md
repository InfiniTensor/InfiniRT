# Build and Test

InfiniRT uses CMake and C++17.

## Common Options

```bash
-DWITH_CPU=ON
-DWITH_NVIDIA=ON
-DWITH_ILUVATAR=ON
-DWITH_METAX=ON
-DWITH_MARS=ON
-DWITH_MOORE=ON
-DWITH_HYGON=ON
-DWITH_CAMBRICON=ON
-DWITH_ASCEND=ON
-DAUTO_DETECT_DEVICES=ON
-DINFINI_RT_BUILD_TESTING=ON
-DINFINI_RT_BUILD_PERFORMANCE_TESTING=ON
-DINFINI_RT_BUILD_DOCS=ON
-DINFINI_RT_ENABLE_NVML=ON
-DINFINI_RT_BUILD_TELEMETRY_EXAMPLE=ON
```

Only one GPU backend can be enabled in a build. CPU can be enabled together
with a GPU backend. If no backend option is enabled, CPU is enabled by default.

## Iluvatar CoreX toolchain

The Iluvatar configuration looks for `clang++` in `/usr/local/corex/bin` and
uses `ILUVATAR_ARCH=ivcore20` by default. Set `CMAKE_CUDA_COMPILER` and
`ILUVATAR_ARCH` to match the CoreX SDK and target GPU when needed. The default
`CMAKE_CUDA_ARCHITECTURES=OFF` prevents CMake
from adding another architecture flag; an explicitly configured value is
preserved. An existing build directory may retain its previous CUDA flags and
architectures: use a fresh build directory or update its CMake cache when
reconfiguring.

## Hygon SDK and host driver

DTK supplies the CUDA-compatible compiler and Runtime, plus the RSMI headers
and library used by Telemetry. HYHAL provides driver-side userspace components.
Container deployments need access to the host devices and compatible driver
libraries; a DTK installation may require the host `/opt/hyhal` directory.
The configured architecture is detected from `rocminfo` when available and
otherwise defaults to `gfx906`; set `HYGON_ARCH` when a different target is
required.

## CPU Build

```bash
cmake -S . -B build \
  -DCMAKE_INSTALL_PREFIX=/path/to/infini-rt-prefix \
  -DWITH_CPU=ON \
  -DINFINI_RT_BUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build
```

The CPU backend requires OpenMP.

## NVIDIA Build

```bash
cmake -S . -B build \
  -DCMAKE_INSTALL_PREFIX=/path/to/infini-rt-prefix \
  -DWITH_CPU=ON \
  -DWITH_NVIDIA=ON \
  -DINFINI_RT_BUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build
```

The NVIDIA backend requires the CUDA toolkit. The installed public headers may
include CUDA headers, so consumers also need access to the CUDA include
directory when compiling against an NVIDIA build.

Telemetry adapters use optional management SDK headers and dynamically
load their libraries. See [hardware telemetry](api/telemetry.md) for the
supported backends, optional example, and device-scope requirements.

## Generated Public Headers

During CMake configuration, InfiniRT generates backend-specific public headers
under `generated/include`. The generated headers match the backend options used
for that build and are installed with the hand-written headers.

Generation writes into the source tree. Use separate source copies when building
different backend configurations, or reconfigure before switching between them.

The recommended consumer include remains:

```cpp
#include <infini/rt.h>
```

## Tests

Enable tests with:

```bash
-DINFINI_RT_BUILD_TESTING=ON
```

Run them with:

```bash
ctest --test-dir build --output-on-failure
```

The `test_install_consumer` test installs InfiniRT to a temporary prefix, uses
`find_package(InfiniRT CONFIG REQUIRED)` from a separate CMake project, links
that project to `InfiniRT::infinirt`, and runs it.

## Performance Tests

Performance tests are built separately from functional tests:

```bash
cmake -S . -B build-perf \
  -DCMAKE_BUILD_TYPE=Release \
  -DWITH_CPU=ON \
  -DINFINI_RT_BUILD_PERFORMANCE_TESTING=ON
cmake --build build-perf -j
ctest --test-dir build-perf -L performance --output-on-failure
```

Collect JSON results with:

```bash
python3 scripts/run_performance_tests.py \
  --build-dir build-perf \
  --backend cpu \
  --output perf-current.json
```

Compare two local runs with:

```bash
python3 scripts/compare_performance_results.py \
  --baseline perf-baseline.json \
  --candidate perf-current.json
```

Each result reports `unit`, `mean`, and `median` as separate fields. The default
memory sweep runs up to 16 MiB; set `INFINI_RT_PERF_ENABLE_LARGE=1` to include
the 256 MiB case.

## Documentation

Enable the Doxygen documentation target with:

```bash
cmake -S . -B build -DINFINI_RT_BUILD_DOCS=ON
cmake --build build --target infinirt_docs
```

The generated HTML is written to `build/docs/reference/html` under the source
tree.

To preview the generated structure, serve the HTML directory:

```bash
python3 -m http.server 8000 --directory build/docs/reference/html
```

The Documentation Pages workflow uses the same `infinirt_docs` target. Pull
requests build and upload the generated HTML as a Pages artifact for
validation; pushes to `master` deploy it to GitHub Pages.
