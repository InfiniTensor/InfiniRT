# Unmodified consumer checks

The Linux harness uses an isolated directory with fresh checkouts, including
their pinned submodules. It writes build outputs, Xmake configuration, installed
prefixes and logs there. Use separate directories for different SDKs and runs.

| Name | Revision |
| --- | --- |
| ref | Candidate InfiniRT on d648fe2667e3ff94c9b235e51e1bf36f523a0390 |
| LM | InfiniLM 336b7604ca8c84543c6adb745a6721ce414b5a19 |
| IT | InfiniTensor bd6a902a423a275c41e26f37cf7f4a05cc019981 |

The reference configuration uses GCC 13, CMake 3.28, Ninja, Xmake, Python
3.11 development headers, CUDA 12.8, SM89, NCCL and C++11 ABI mode 1.
Provide the projects' normal build dependencies and caches. The native SDK
uses CPU and NVIDIA providers without ATen. The InfiniLM targets here are
the native runtime and its tests. The Python test uses an independently
installed package.

From the parent of the three directories, run the following commands.

```bash
export CUDA_HOME=/usr/local/cuda-12.8 NCCL_HOME=/usr/local/nccl_cuda_12.8
export PYTHON=python3.11 CMAKE_CUDA_ARCHITECTURES=89
bash ref/tests/compat/build.sh
# Repeat just the ABI and framework checks on the installed prefixes
bash ref/tests/compat/check_exports.sh rt-lm final
bash ref/tests/compat/run_frameworks.sh
```

The export check compares the C++ runtime symbols provided by InfiniRT
d648fe2 with the candidate under the same build configuration. Run the
framework checks as well to exercise the ABI with existing binaries.

- A uses the original RT of each consumer.
- B retains its original binaries and selects only the new RT via the loader.
- C builds the same unmodified source against the candidate prefix. Keep
  InfiniOps and InfiniCCL fixed within each comparison.
- The bridge checks import framework-owned allocations into the optional
  physical tensor API. They exercise offset, lifetime and device data without
  migrating the frameworks' internal storage implementations.

The paths, interpreter and architecture above describe one reference host.
Override them for your SDK. Without an architecture override CMake selects
the default. Set CUDART_LIBRARY to an explicit runtime path if the unversioned
libcudart.so is unavailable. The timing driver preserves CUDA_VISIBLE_DEVICES
and CUDA_DEVICE_ORDER, including an empty mask, in each clean child process.
Each sample reports its PCI bus ID and CUDA driver and runtime API versions.
The driver rejects a change of device or version within a comparison. To apply
a site-specific environment audit, put `check_env.py` in the parent directory.
The driver runs it before every sample and stops on nonzero status.
Set `LM_SITE` to the absolute directory
containing the existing `_infinilm` extension and `infinilm/_lib`,
`LM_PYTHON` to its interpreter and `QWEN_MODEL` to the offline model
directory. Use a quiet, dedicated GPU. Each run writes to `evidence/`.
Archive results before repeating the same case.

```bash
python3 ref/tests/compat/paired.py lm-B lm-C it-B it-C
python3 ref/tests/compat/paired.py eager-B graph-B
```

By default the driver reports results without enforcing a threshold. Pass
`--strict` to require a mean ratio of at least 1 and a lower bound of at
least 0.99, or `--min-mean RATIO` for a specified minimum mean. A failed
gate returns nonzero after writing all requested results. Invalid timings
and mismatched tokens always fail, even without a performance threshold.
The runner discovers one InfiniLM build containing test_tensor_empty_view per
checkout and writes a .paths file beside each benchmark. Regenerate these
files with run_frameworks.sh after moving or rebuilding a checkout.

Run `python3 ref/tests/compat/test_paired.py` to check this logic without a GPU.

The driver starts a new process per sample, alternates order and checks
library resolution. It records eight paired ratios per case and a one-sided
95% Student lower bound. Compare each case independently. Verify actual
graph execution separately with a diagnostic trace. Requesting graph mode
alone cannot rule out fallback. The memory field is device usage after
warmup, not peak allocation.
For rollback, restart with the original SDK and binary search paths. Never
hot-swap a runtime underneath existing streams, graphs or allocations.

For device-only Hygon replay, synchronization and stream pool benchmarks,
see [runtime microbenchmarks](../performance/README.md).

## Single submission and replay completion

Build `async_replay.cc` with C++17, pthreads and the installed accelerator
SDK. The configured default backend must support graph capture and D2D.
For example, with a CUDA-enabled installation:

~~~bash
c++ -std=c++17 -O2 -pthread -I"$NEXT/include" -I"$CUDA_HOME/include" \
    async_replay.cc -L"$NEXT/lib" -L"$CUDA_HOME/lib64" -linfinirt -lcudart -o async_replay
LD_LIBRARY_PATH="$NEXT/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH" ./async_replay
~~~

This checks 64 changing 1 MiB inputs byte for byte. The last replay transfers
the graph to its completion queue and waits from another thread. With two
visible devices that thread selects device 1 and checks that waiting restores
it. A zero timeout can report either pending or ready, depending on the SDK.

### Memory bridge with legacy disabled

The independent `memory` consumer selects its LM adapter from the installed
RT package. With `INFINI_RT_BUILD_LEGACY=OFF` it binds a second MemoryClient
to a separate LM stream and retains allocations through the LM Memory
deleter. Check for `MODERN_BRIDGE_OK` and the framework PASS marker. With
legacy enabled the same test exercises the ReusableMemoryPool adapter.
Build in separate directories and verify the selected library path. Both
variants use unmodified framework memory objects and test sharing, adjacent
coalescing, handoff and final release. Neither runs a training step.
