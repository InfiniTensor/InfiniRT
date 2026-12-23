"""End-to-end benchmark for a pre-existing InfiniLM package, no source changes."""

import ctypes
import json
import os
import sys
import time
from pathlib import Path

from infinilm import LLM, SamplingParams


def loaded():
    files = {
        Path(line.split()[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libinfinirt.so" in line
    }
    if files != {Path(os.environ["EXPECT_RT"]).resolve()}:
        raise RuntimeError(f"wrong InfiniRT: {files}")
    return str(files.pop())


def sync():
    if cuda.cudaDeviceSynchronize():
        raise RuntimeError("device sync failed")


def run():
    return (
        model.generate(
            ["The capital of China is"], sampling_params=params, use_tqdm=False
        )[0]
        .outputs[0]
        .token_ids
    )


cuda = ctypes.CDLL(os.environ.get("CUDART_LIBRARY", "libcudart.so"))
start = time.perf_counter()
model = LLM(
    sys.argv[1],
    device="cuda",
    dtype="bfloat16",
    max_batch_size=1,
    max_tokens=256,
    cache_type="static",
    max_cache_len=256,
    enable_prefix_caching=False,
    enable_graph=sys.argv[2] == "graph",
)
params = SamplingParams(max_tokens=32, ignore_eos=True, temperature=0.0, top_k=1)
sync()
boot = time.perf_counter() - start
start = time.perf_counter()
reference = list(run())
for _ in range(2):
    if list(run()) != reference:
        raise RuntimeError("warmup mismatch")
sync()
warm = time.perf_counter() - start
path = loaded()
free, total = ctypes.c_size_t(), ctypes.c_size_t()
if cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)):
    raise RuntimeError("memory query failed")
sync()
begin = time.perf_counter()
results = [run() for _ in range(10)]
sync()
elapsed = time.perf_counter() - begin
if len(reference) != 32 or any(list(x) != reference for x in results):
    raise RuntimeError("generation mismatch")
device, driver, runtime = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
pci = ctypes.create_string_buffer(32)
if (
    cuda.cudaGetDevice(ctypes.byref(device))
    or cuda.cudaDeviceGetPCIBusId(pci, len(pci), device)
    or cuda.cudaDriverGetVersion(ctypes.byref(driver))
    or cuda.cudaRuntimeGetVersion(ctypes.byref(runtime))
):
    raise RuntimeError("CUDA device metadata unavailable")
print("DEVICE", pci.value.decode(), driver.value, runtime.value)
print(
    "JSON",
    json.dumps(
        {
            "path": path,
            "seconds": elapsed,
            "us": elapsed * 1e6 / 320,
            "tokens": reference,
            "load": boot,
            "warm": warm,
            "used": total.value - free.value,
        }
    ),
    flush=True,
)
