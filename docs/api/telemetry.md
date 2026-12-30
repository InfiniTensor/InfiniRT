# Hardware Telemetry API

## Overview

The telemetry API queries an explicit `infini::rt::Device` independently of
Runtime's current backend and device. It is synchronous, read-only, and does
not select a device, synchronize it, or allocate device memory. It is exported
from `infinirt` and requires no vendor management SDK in consumer headers.
Support varies by device, driver, SDK, permissions and configuration.

## Usage

```cpp
#include <infini/rt/telemetry.h>
#include <iostream>

namespace rt = infini::rt;
namespace tel = infini::rt::telemetry;

int main() {
  tel::MetricRequest requests[] = {
      {tel::MetricId::kMemoryFree},
      {tel::MetricId::kComputeUtilizationRatio},
  };
  tel::MetricResult results[2]{};
  auto status = tel::Query(rt::Device{rt::Device::Type::kNvidia, 0},
                           requests, 2, results);
  if (status != tel::QueryStatus::kSuccess) return 1;
  if (results[0].status == tel::MetricStatus::kSuccess)
    std::cout << "Free memory (B): " << results[0].uint64_value << '\n';
  if (results[1].status == tel::MetricStatus::kSuccess)
    std::cout << "Compute utilization: " << results[1].double_value << '\n';
  return 0;
}
```

For an optional example, configure `INFINI_RT_BUILD_TELEMETRY_EXAMPLE=ON`
and run `infinirt_telemetry_example 0 --backend=nvidia`. Use `--backend=cpu`
to exercise CPU fallback.

## API Reference

`Query(device, requests, count, results)` accepts arrays of `count` nonoverlapping
`MetricRequest` and `MetricResult` elements. Both may be null when `count` is
zero; otherwise both must be non-null. Results are initialized and correspond
positionally to requests. When `requests` is null and `results` is not, output
elements are initialized even though the overall status is invalid argument.
Unknown IDs are reported per metric. A nonnegative out-of-range index is
validated only when the corresponding backend path can query a device count.

`QueryStatus::kSuccess` means processing completed; check each `MetricStatus`
before reading the indicated `ValueType` field. A measured zero is valid.
`backend_error` carries a raw vendor error where available, not a portable code.
Strings are NUL-terminated in the fixed 128-byte field.

## Metric Definitions

`uint64` values use `uint64_value`, ratios and power use `double_value`, and
strings use `string_value`. Ratios are fractions,
except that PCIe throughput/capacity ratios can exceed one.

| Metric ID (`k` prefix) | Type / unit | Meaning |
| --- | --- | --- |
| DeviceName, DeviceUuid, PciBusId | string | Device name, vendor UUID, and PCI address |
| MemoryTotal, MemoryFree | uint64, B | Device memory total and free capacity; free does not guarantee allocatable memory |
| MemoryUsedRatio | double, ratio | Capacity used / total; reservations and rounding depend on backend |
| ComputeUtilizationRatio | double, ratio | Vendor-reported device or principal compute-engine utilization; not occupancy, FLOPS or remaining compute capacity |
| MemoryUtilizationRatio | double, ratio | Vendor-reported memory activity or resource utilization; see backend semantics below |
| CoreClock, MemoryClock | uint64, MHz | Current core and memory clock; clock domains depend on the backend |
| PowerUsage, PowerLimit | double, W | Reported power usage and configured power limit |
| ChipTemperature | uint64, °C | Chip temperature |
| PcieTxThroughput, PcieRxThroughput | uint64, B/s | Device-relative transmitted and received PCIe throughput |
| PcieLinkGeneration, PcieLinkWidth | uint64 | Current negotiated generation and lane count |
| PcieLinkPayloadCapacity | uint64, B/s | One-direction theoretical line capacity after physical encoding and before protocol overhead, Gen 1–5 |
| PcieTxBandwidthRatio, PcieRxBandwidthRatio | double, ratio | Throughput divided by the theoretical one-direction encoded capacity |

PCIe Gen 1–2 uses 8b/10b, Gen 3–5 uses 128b/130b; Gen 6+ is not
converted. Capacity and throughput are not guaranteed available bandwidth.
Ratios are not bus busy-time measurements and are not clamped. Different SDK
calls in a batch do not form an atomic snapshot.

## Backend support

The team tested all seven original adapters on hardware. The table describes
implemented metrics. Availability depends on SDK version, hardware, driver
and permissions. The shared dispatch and scope checks have separate mock tests.

| Metric group | NVIDIA | Moore Threads | MetaX | Iluvatar | Ascend | Hygon | Cambricon |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Name / UUID / PCI ID | Yes | Yes | Yes | Yes | Name / PCI ID only | Name / PCI ID only | Yes |
| Memory total / free / used ratio | Yes | Yes | Yes | Yes | Yes, HBM | Yes, VRAM | Yes |
| Compute utilization | Yes | Yes | Yes | Yes | Yes, NPU | Yes, device busy | Yes, average core |
| Memory utilization | Yes | — | — | Yes | Yes, HBM bandwidth | Yes, memory busy | — |
| Core / memory clock, power, temperature | Yes | Yes | Yes | Yes | Yes | Yes | Core, power, temperature |
| Power limit | Yes | — | — | — | — | Yes | Yes |
| PCIe generation / width / capacity | Yes | Yes | Yes | Yes | — | Yes | Yes |
| PCIe TX/RX throughput / ratios | Yes | — | Yes | Yes | — | — | — |

Memory activity and compute utilization use vendor-specific counters.
Ascend reports HBM bandwidth utilization and overall NPU activity. Hygon
reports memory busy time and device busy time. Iluvatar exposes IXML memory
and GPU utilization. Moore Threads uses graphics core utilization, Cambricon
uses average MLU core utilization and MetaX uses GPU utilization.

Ascend reports HBM capacity usage via DCMI type 6, independently of the
total and free readings. Ascend and Cambricon capacities use 1024² bytes
per reported unit. Other adapters derive the used ratio from total and free
bytes. Hygon reads VRAM usage and subtracts it from total to calculate free
memory. Iluvatar and MetaX convert PCIe counters using 1000 B per KB.

## Device scope

The device index is the Runtime-visible logical ordinal in this process.
For each query the NVIDIA adapter reads the CUDA PCI address and UUID for
that ordinal, locates the NVML handle by PCI address, and verifies the UUID.
An NVML enumeration index is never used as a CUDA ordinal.

Only verified whole devices (bare metal or GPU passthrough) are accepted.
NVML must report virtualization mode and either disabled MIG or a GPU without
MIG support. A missing scope symbol, ambiguous mapping, mismatched UUID,
vGPU or active MIG yields `kDeviceUnmappable` for all known metrics. The
adapter never substitutes parent-card values for a partition. Mapping and
scope are checked again for every batch, including after a successful query.
Moore Threads verifies device identity and MPC mode. MetaX checks the
device identity and virtualization mode. Cambricon verifies PCI address and
UUID and checks MIM and sMLU when CNDev exposes them.

Ascend, Iluvatar and Hygon require the caller to confirm whole-device
deployment for each query. Cambricon requires this confirmation when it
cannot check both partition modes. Without confirmation these adapters
return `kDeviceUnmappable` for affected metrics. Use the following only
for a known whole-device deployment, never for a partition or a virtual
device of unknown scope.

```cpp
tel::QueryOptions options;
options.whole_device_confirmed = true;
auto status = tel::QueryWithOptions(rt::Device{rt::Device::Type::kAscend, 0},
                                    requests, 2, results, options);
```

The example accepts `infinirt_telemetry_example 0 --backend=ascend --whole-device`.
Confirmation cannot override an identity mismatch or a detected partition.
Ascend still checks the ACL to DCMI device ID round trip, Iluvatar checks
PCI address and UUID, and Hygon checks the Runtime to RSMI mapping.

## Status codes

| Metric status | Meaning |
| --- | --- |
| `kBackendNotEnabled` | Runtime was built without the requested backend. |
| `kNotImplemented` | No implementation for this metric or enabled backend, including Kunlun. |
| `kNotSupported` | Unknown metric, CPU fallback, missing optional reading symbol or unsupported device metric. |
| `kLibraryUnavailable` | Management adapter disabled, SDK absent or incompatible, or missing library or initialization symbol. |
| `kDeviceUnmappable` | The adapter could not verify the requested device scope. |
| `kPermissionDenied` | The driver denied access to a reading. |
| `kQueryFailed` | A reading failed or contained invalid values. |
| `kSuccess` | The value is available in the indicated field. |

## Sampling and concurrency

Each call owns a batch cache. Duplicate requests, shared memory and
utilization readings, and PCIe calculations reuse their dependencies within
that batch. A failed dependency propagates its status to the derived metric.
Concurrent calls must supply independent output arrays.

`observation_time_ns` records software UTC Unix nanoseconds after observation.
`hardware_sample_time_ns` and `sampling_window_ns` are zero when unknown.
NVML PCIe throughput is converted from KB/s using 1000 B per KB and a
20 ms window. Compute utilization measures time with at least one kernel
running. Memory utilization measures time with global memory reads or
writes. Core clock uses the SM domain.

## Build and verification

Linux builds select one accelerator backend, optionally alongside CPU.
CMake compiles the selected adapter against management SDK headers without
linking the management library. If a feature group is missing, CMake retries
with the compatible groups. Incompatible required declarations disable the
adapter while keeping Runtime available. Libraries are loaded on first use.
To supply headers outside the default search paths, set the matching variable.

| CMake variable | Header |
| --- | --- |
| `INFINI_RT_NVML_INCLUDE_DIR` | `nvml.h` |
| `INFINI_RT_CNDEV_INCLUDE_DIR` | `cndev.h` |
| `INFINI_RT_MTML_INCLUDE_DIR` | `mtml.h` or `mtml_2.2.0.h` |
| `INFINI_RT_MXSML_INCLUDE_DIR` | `MxSml.h` |
| `INFINI_RT_MXSML_EX_INCLUDE_DIR` | `MxSmlExtension.h` |
| `INFINI_RT_IXML_INCLUDE_DIR` | `ixml.h`, or an explicitly supplied `api.h` declaring native `ixml` / `IXML` names |
| `INFINI_RT_DCMI_INCLUDE_DIR` | `dcmi_interface_api.h` |
| `INFINI_RT_RSMI_INCLUDE_DIR` | `rocm_smi.h` and its SDK dependencies |

Use `INFINI_RT_ENABLE_NVML=OFF` to skip NVML discovery or
`INFINI_RT_ASCEND_HBM_BW=OFF` to disable the DCMI HBM bandwidth reading.

With `INFINI_RT_BUILD_TESTING=ON`, run
`ctest --test-dir build -R telemetry --output-on-failure`.
On Unix, the mock suite exercises mapping, missing symbols, partial errors,
concurrency and incompatible headers without a GPU.
NVIDIA builds also include `test_telemetry_device`. It checks CUDA ordinal
mapping and current-device preservation and reports a skip if no verified
device can be sampled. On a two-GPU host, repeat that test in separate
processes with `CUDA_VISIBLE_DEVICES=0,1` and `CUDA_VISIBLE_DEVICES=1,0`.
