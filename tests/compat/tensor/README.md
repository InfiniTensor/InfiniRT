# RT-owned storage integration test

This standalone Linux test uses the unmodified Tensor sources of InfiniLM
(0089e459) and InfiniTensor (bd6a902a). Place their source trees in
`$deps/InfiniLM` and `$deps/InfiniTensor`. Place the spdlog, nlohmann/json
and InfiniOps include roots under `$deps/spdlog`, `$deps/json` and
`$deps/ops`. Use a Release installation of InfiniRT with one accelerator
backend. The fixture links the reachable sections of the Tensor sources.
To reuse an archive compiled from those same translation units with
function and data sections, pass `-DFRAMEWORK_ARCHIVE=/path/to/libframeworks.a`.

```sh
cmake -S tests/compat/tensor -B build/bridge -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$prefix" -DDEPS="$deps"
cmake --build build/bridge -j4
build/bridge/bridge
```

For the three-way device test, also pass `-DTORCH_DIR=/path/to/torch`
with a compatible C++ ABI and CUDA or HIP build of PyTorch. Add its
`lib` directory and the adjacent `torch.libs` to the library search path.

The test compares the logical origin of a sliced RT tensor with an
InfiniLM narrow, an InfiniTensor sub-Blob and optionally a transposed
ATen alias. InfiniTensor's test runtime releases a retained RT owner
when the root Blob dies. ATen performs in-place arithmetic. Copies to
and from the host initialize and check values only. Device fences order
ATen work for this test. These are Tensor-level checks, with no graph
executor or model required.
