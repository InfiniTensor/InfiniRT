# Unmodified consumer checks

The Linux harness uses an isolated directory with fresh checkouts, including
their pinned submodules. It writes build outputs, Xmake configuration, installed
prefixes and logs there. Use separate directories for different SDKs and runs.

| Name | Revision |
| --- | --- |
| ref | Candidate InfiniRT on d648fe2667e3ff94c9b235e51e1bf36f523a0390 |
| Core | InfiniCore 1ab85ef1d3c2bce49edf1fc73a5b48becaf7552e |
| LM | InfiniLM 336b7604ca8c84543c6adb745a6721ce414b5a19 |
| IT | InfiniTensor bd6a902a423a275c41e26f37cf7f4a05cc019981 |

The reference configuration uses GCC 13, CMake 3.28, Ninja, Xmake, Python
3.11 development headers, CUDA 12.8, SM89, NCCL and C++11 ABI mode 1.
Provide the projects' normal build dependencies and caches. The native SDK
uses CPU and NVIDIA providers without ATen. The InfiniLM targets here are
the native runtime and its tests. The Python test uses an independently
installed package.

From the parent of the four directories, run the following commands.

```bash
export CUDA_HOME=/usr/local/cuda-12.8 NCCL_HOME=/usr/local/nccl_cuda_12.8
bash ref/tests/compat/build.sh
# Repeat just the ABI and framework checks on the installed prefixes
bash ref/tests/compat/audit_legacy.sh
bash ref/tests/compat/run_frameworks.sh
```

The ABI audit compares original headers, preprocessed declarations, actual
dynamic exports and a C client built with each SDK. It also runs the old
client with the new library. Compare within the same device configuration.

- A uses the original RT of each consumer.
- B retains its original binaries and selects only the new RT via the loader.
- C builds the same unmodified source against the candidate prefix. Keep
  InfiniOps and InfiniCCL fixed within each comparison.
- The bridge checks import framework-owned allocations into the optional
  physical tensor API. They exercise offset, lifetime and device data without
  migrating the frameworks' internal storage implementations.

For timing, put the environment auditor `check_env.py` from the evidence
bundle in the parent directory. Set `LM_SITE` to the absolute directory
containing the existing `_infinilm` extension and `infinilm/_lib`,
`LM_PYTHON` to its interpreter and `QWEN_MODEL` to the offline model
directory. Use a quiet, dedicated GPU. Each run writes to `evidence/`.
Archive results before repeating the same case.

```bash
python3 ref/tests/compat/paired.py c-B lm-B lm-C it-B it-C
python3 ref/tests/compat/paired.py eager-B graph-B
```

The driver starts a new process per sample, alternates order and checks
library resolution. It records eight paired ratios per case and a one-sided
95% Student lower bound. Compare each case independently. Verify actual
graph execution separately with a diagnostic trace. Requesting graph mode
alone cannot rule out fallback. The memory field is device usage after
warmup, not peak allocation. The C microbenchmark leaves unused counters zero.
For rollback, restart with the original SDK and binary search paths. Never
hot-swap a runtime underneath existing streams, graphs or allocations.
