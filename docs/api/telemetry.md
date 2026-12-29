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
and run `infinirt_telemetry_example 0 --backend=nvidia`. The example also
accepts `moore`, `metax`, `iluvatar`, `ascend`, `hygon` and `cambricon` for
the corresponding adapters; metric availability depends on the backend.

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
| DeviceName, DeviceUuid, PciBusId | string | Device name, vendor UUID, and PCI address; Ascend name is the DCMI chip name |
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

## Backend Support

`Yes` means implemented, conditional on the SDK, device and permissions;
it does not imply hardware validation. `—` means not implemented.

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

T-Head telemetry has reserved, unverified adapter logic and is excluded from
this table.

The `MemoryUtilizationRatio` metric uses vendor-specific measurements:

| Backend | Measurement |
| --- | --- |
| NVIDIA | Fraction of the NVML sample period with global memory reads or writes. |
| Ascend | DCMI HBM bandwidth utilization; the sampling window is unspecified. |
| Hygon | RSMI percentage of time device memory is in use; the sampling window is unspecified. |
| Iluvatar | Vendor-reported memory activity; sampling semantics depend on the SDK. |
| Moore Threads, MetaX, Cambricon | Not implemented. |

The metric is intended to describe memory activity or resource use, rather than
capacity usage. Values and sampling windows may differ across backends.

NVIDIA compute utilization is the fraction of the NVML sample period with at
least one kernel executing. Moore Threads reports graphics core utilization;
Hygon reports device busy time when any sub-block is working; Ascend reports
NPU overall utilization; Cambricon reports average MLU core utilization;
MetaX reports GPU utilization with an undocumented sampling method. Iluvatar
reports device utilization through IXML; sampling semantics depend on the SDK.

Core clock domains differ: NVIDIA uses SM, Ascend uses AI Core, Hygon uses
system clock, and Moore Threads uses graphics core clock. Temperature sensor
locations can also differ: Hygon uses the edge sensor, while Moore Threads
reports graphics core temperature. Memory clock interpretation may vary by SDK
and should not be used alone to infer bandwidth.

Hygon queries average power first. If that function is missing or reports the
metric as unsupported, it uses the optional generic RSMI power query, which can
report average or instantaneous power. NVIDIA reports instantaneous power on
GA100 and older devices, and one-second average power on Ampere devices other than GA100
and newer devices. NVIDIA and Moore Threads describe power usage as including
the device and associated circuitry. Other sampling windows and sensor scopes
require verification.

Hygon VRAM free is total minus used. PCIe generation comes from the current
transfer rate, not the frequency-array index. PCIe throughput and ratios are
not implemented. RSMI's integer unique ID is not exposed as a UUID.

NVIDIA PCIe throughput uses the NVML KB/s contract, interpreted as 1000 B/s
per KB/s, with a documented 20 ms interval. Iluvatar IXML KB/s and MetaX
MXSML KBytes/s use the same decimal convention; their direction, traffic scope,
window and unit behavior still require target SDK and hardware verification.
For MetaX, TX/RX direction is inferred from the device-scoped counter names.
Ascend HBM total/free uses DCMI `memory_size` and `memory_usage`, interpreted
as units of 1024² bytes. That convention and device scope require validation
against the target SDK and `npu-smi`. Its capacity ratio uses the separately
reported, percentage-resolution DCMI type 6 value.

Cambricon memory is CNDev physical total/used in MiB; free is total minus used.
Core clock is IPU frequency, and chip temperature is the chip-top sensor.
PCIe throughput and memory clock are not implemented.

CPU telemetry metrics are unsupported.

## Status Codes

Overall `QueryStatus` is `kSuccess`, `kInvalidArgument`, `kInvalidDevice` or
`kError`. Metric statuses are `kSuccess`, `kNotSupported` (unknown metric,
missing optional symbol or vendor unsupported), `kBackendNotEnabled`,
`kLibraryUnavailable`, `kNotImplemented`, `kPermissionDenied`, `kQueryFailed`
and `kDeviceUnmappable`. These statuses apply independently to each requested
metric, so one failed metric does not prevent others from succeeding. Missing
or incompatible SDK declarations, runtime libraries, or optional symbols can
produce different statuses depending on the backend and failure stage. For
example, an Ascend build that finds DCMI headers but lacks required adapter
declarations reports `kNotImplemented` for its candidate metrics; absent DCMI
headers report `kLibraryUnavailable`. `backend_error` is diagnostic and may be
zero when no backend error code is available.

## Sampling and Concurrency

`observation_time_ns` is software UTC Unix nanoseconds after observation, or
zero when unknown; a cached PCI ID keeps its original observation time.
`hardware_sample_time_ns` and `sampling_window_ns` are zero when unknown.
NVIDIA PCIe throughput reports the documented 20 ms window. NVML utilization
has a device-dependent window; exact sample time and freshness are unavailable.
Query frequency is not the hardware refresh frequency. Query overhead and
sampling behavior vary by driver and device; request only required metrics on
latency-sensitive paths.

Calls with independent output arrays may run concurrently. The NVIDIA handle
cache uses a mutex only for mapping; Moore, MetaX, Iluvatar and Hygon
serialize queries on the same mapped device. Cambricon serializes CNDev queries
process-wide. Ascend does not add per-device serialization; concurrent DCMI
behavior depends on the SDK. Vendor libraries and
successful mappings are retained for process lifetime to avoid teardown races;
initialization failures may require process restart. Restart after device
visibility, topology, partition, or device-reset changes. Lazy mapping can
allocate host memory; there is no background sampling thread.

## Build and Dependencies

Telemetry is part of `infinirt` for every build. Management headers are private
and management libraries are loaded dynamically. Consumers do not need them
to compile or link, but the corresponding management library is required at
runtime to query metrics. `INFINI_RT_ENABLE_NVML=OFF` disables the NVIDIA
adapter. Optional NVML, MTML, MXSML, IXML, DCMI, RSMI and CNDev headers are
detected at configuration time; a missing adapter does not disable the existing
Runtime. Their per-metric symbols are resolved at runtime. Some SDK compatibility
checks require a set of declarations before compiling the adapter, even if an
individual metric would not be queried. No DCGM or CUPTI dependency is added.

MetaX discovery searches the MACA and driver include directories, including
their `mxsml` subdirectories. Moore discovery searches the MUSA include
directory and its `mtml` subdirectory. If the normal search fails, the build
recursively searches the configured SDK directories for management headers,
without following directory symlinks within them. If that fallback finds
multiple directories, specify the matching directory explicitly; the build
does not choose an arbitrary SDK version. A found directory is cached until
cleared. The headers must still be installed and compatible with the
management library available at runtime.

When automatic header discovery does not find an installed management SDK,
pass the applicable CMake cache variables as directories containing the named
headers (the two MetaX headers may be in the same directory):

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

For example, add `-DINFINI_RT_DCMI_INCLUDE_DIR=/path/to/dcmi/include` to the
Ascend CMake configuration. Runtime SDK paths and libraries still follow the
existing backend configuration; these variables only locate management headers.

The NVIDIA adapter maps the CUDA-visible device by PCI address and UUID, and
rejects MIG-enabled or unverifiable devices. Moore checks UUID, PCI identity,
active virtual devices and MPC state. MetaX checks Runtime UUID against exactly
one non-virtual MXSML device and validates the management handle UUID. These
identity rules must be checked with the deployed SDK.

Cambricon maps the CNRT device by PCI address, verifies CNDev PCI identity and
UUID against CNRT, and rejects duplicate visible PCI addresses. Enabled MIM or
sMLU modes are rejected when the SDK reports them. Unsupported or absent mode
queries cannot rule out every partition; use whole physical devices and verify
the mapping and scope on the target system. CNDev is loaded dynamically.

Hygon matches CUDA-visible PCI identities to exactly one RSMI PCI identity and
rejects duplicate BDFs and nonzero partition IDs. Neither check proves physical
device scope across all virtual-device mechanisms. The adapter assumes a whole
physical device by default; set `INFINI_RT_HYGON_ASSUME_WHOLE=OFF` to refuse
queries when that assumption is not justified. Recheck after topology or
visibility changes. The SDK headers are private, and `librocm_smi64.so` is
dynamically loaded; it must be in the loader search path, for example via an
existing DTK environment. Container deployments may also need a compatible
host HYHAL installation for driver-side runtime dependencies.
See the [RSMI declarations](https://github.com/HYGON-AI/hcu-dcgm/blob/02824fe989092bea7ce37dc48135b18fe2a1250d/pkg/dcgm/include/rocm_smi.h).

Iluvatar, Hygon and Ascend assume whole physical devices by default.
This avoids a separate build flag for ordinary whole-device deployments, but is
not partition detection. Iluvatar cannot reliably detect partitions; Ascend's
ACL/DCMI ID round trip does not distinguish every vNPU. When a Runtime device
is a partition, a successful mapping may refer to the parent device and report
whole-device metrics. Set the corresponding option to `OFF` to refuse such
queries when whole-device scope is uncertain:

| Backend | Whole-device assumption (default `ON`) |
| --- | --- |
| Iluvatar | `INFINI_RT_IXML_ASSUME_WHOLE` |
| Hygon | `INFINI_RT_HYGON_ASSUME_WHOLE` |
| Ascend | `INFINI_RT_ASCEND_ASSUME_WHOLE` |

Ascend HBM bandwidth utilization is also enabled by default through
`INFINI_RT_ASCEND_HBM_BW=ON`. DCMI type 10 may return a meaningless zero in
PCIe passthrough VMs and their containers; set it to `OFF` in these environments
or when the metric scope is unknown. Re-evaluate the settings after deployment
or visibility changes.
