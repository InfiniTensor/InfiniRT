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

The timing driver constructs a clean environment for each process. To apply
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
Run `python3 ref/tests/compat/test_paired.py` to check this logic without a GPU.

The driver starts a new process per sample, alternates order and checks
library resolution. It records eight paired ratios per case and a one-sided
95% Student lower bound. Compare each case independently. Verify actual
graph execution separately with a diagnostic trace. Requesting graph mode
alone cannot rule out fallback. The memory field is device usage after
warmup, not peak allocation.
For rollback, restart with the original SDK and binary search paths. Never
hot-swap a runtime underneath existing streams, graphs or allocations.

## Hygon graph replay after a wait

Build once with the master SDK and run the identical executable against both
libraries. Keep the DTK library paths in the environment. Use an idle device.

~~~bash
set -e
g++ -std=c++17 -O3 tests/compat/hygon_replay.cc -o replay \
    -I"$BASE/include" -I"$CUDA_HOME/include" \
    -L"$BASE/lib" -L"$CUDA_HOME/lib64" -linfinirt -lcudart -lcuda -pthread
order=("$BASE" "$NEXT")
for i in audit 0 1 2 0 1 2; do
    for sdk in "${order[@]}"; do
        echo "$i $sdk"
        LD_LIBRARY_PATH="$sdk/lib:$LD_LIBRARY_PATH" ./replay "$i"
    done
    order=("${order[1]}" "${order[0]}")
done
~~~

The audit checks every byte after 64 input changes. Timing rotates three
fresh-stream cases with no waits (0), a single wait before warmup (1), and
a wait before every launch (2). Compare paired total_us values for each
shape, wait pattern and stream type. The replay stream is either created by
InfiniRT (nonblocking=0) or supplied by the SDK with cudaStreamNonBlocking
(nonblocking=1). Each measurement includes the final synchronization
after 5,000 launches. submit_us excludes that synchronization. Use the Hygon
CTest for concurrent correctness and polling coverage.

For repeatable Linux measurements, check the CPU and device NUMA topology
with `lscpu -e=CPU,NODE,CORE` and `rocm-smi --showtoponuma`. DTK helper
threads can expand their CPU masks even when the process starts under
`taskset`. Pick idle, distinct physical cores near the card. Set `MAIN` to
one core and `AUX` to a comma-separated list of one core per helper, in
increasing thread-ID order. Replace the launch line above with

~~~bash
REPLAY_AUX_CPUS="$AUX" LD_LIBRARY_PATH="$sdk/lib:$LD_LIBRARY_PATH" \
    taskset -c "$MAIN" ./replay "$i"
~~~

With this option the benchmark binds its own helpers before warmup and
checks thread identities and affinity before and after timing. A count
mismatch reports the observed number of helpers. A failed check exits
with status 5. Leave `REPLAY_AUX_CPUS` unset for the default behavior.
Run audit separately under the same placement. For a noisy comparison
alternate BASE/NEXT/NEXT/BASE and NEXT/BASE/BASE/NEXT blocks, using the
same offset within each block. Compare the two BASE runs and the two
NEXT runs in each block to measure same-library variation.

## Hygon synchronization and readback

Build `hygon_completion.cc` with the same command as `hygon_replay.cc` above,
changing the output name to `completion`. Select two idle devices. Run each
case in a fresh process with either SDK on the library path. Alternate which
library goes first over at least eight pairs.

~~~bash
for phase in eager drained peer; do
    LD_LIBRARY_PATH="$sdk/lib:$LD_LIBRARY_PATH" ./completion "$phase"
done
~~~

`eager` never submits a graph. `drained` completes a graph on each device
before timing. `peer` measures the first card while the second still has a
graph batch awaiting its explicit completion call. The program prints the
phase, operation, sample number and microseconds per call, taking the slower
worker for concurrent measurements. Compare the mean of the five samples
per process for each operation separately. Each sample includes 10,000
empty synchronizations or 600 synchronous reads. Input changes and output
checks are outside the timed region.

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
