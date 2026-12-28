# CPU affinity for Linux workers

The Linux install includes `bin/infinirt-bind`, a Python 3 launcher that runs
before the worker imports the framework or creates thread pools. Installing
InfiniRT alone leaves the host's scheduling policy unchanged.

## Enable once in the worker command

Put the install prefix's `bin` directory on `PATH`. Prefix the command for
**each worker** with `infinirt-bind --`. Keep the original device selection
and worker count. A worker should use one accelerator.

```bash
# Single worker on device 6.
CUDA_VISIBLE_DEVICES=6 infinirt-bind -- python train.py

# Use the same entry point for any local worker count and device order.
CUDA_VISIBLE_DEVICES=7,3,0,4 torchrun --standalone --nproc-per-node=4 \
    --no-python infinirt-bind -- python train.py

# Preview all workers in a two-device allocation without starting training.
CUDA_VISIBLE_DEVICES=1,5 infinirt-bind --dry-run
```

With a custom launcher, set `LOCAL_RANK` and `LOCAL_WORLD_SIZE` in the
worker environment before invoking the prefix. Leave the supervisor unbound.
The prefix preserves arguments, PID, device visibility, thread counts and
memory policy. Use `--verbose` to log a single placement record to stderr.

## How placement works

1. Read the process's Linux CPU affinity and NUMA topology. Keep one allowed
   hardware thread per physical core.
2. Assign disjoint groups of cores to all accelerator slots on the host.
   The default `auto` policy distributes slots by available physical core
   count, honors PCI locality up to each node's capacity, then places the
   remaining slots on nodes with free capacity.
3. Look up the slot for `LOCAL_RANK` in the ordered visibility list. If each
   worker sees only its own device, use that device. Apply the CPU mask,
   verify it and execute the worker with `exec`.

For instance, concurrent jobs using `6`, `1,5` and `7,3,0,4` each have a
rank zero. Those ranks get the distinct CPU groups of slots 6, 1 and 7.
The group for slot 7 stays the same when it is used alone. This leaves the
cores of unused slots available for other jobs. Stable separation requires
the same host inventory, permitted CPU mask and policy across jobs, and
distinct physical devices. An external scheduler still owns reservations.
A worker or a threaded library can change its affinity after startup.

## Device numbering

The launcher recognizes the `*_VISIBLE_DEVICES` variables of CUDA, HIP, ROCR,
MACA, ASCEND_RT, ASCEND, CNRT, CN, MLU and CAMBRICON. Set only the variables
required by your stack. Multiple aliases must describe the same ordered list.
When no list is set, local ranks index the host inventory.

- Numeric IDs assume PCI order on NVIDIA, MetaX, Hygon and Cambricon.
  For CUDA ordinal masks, configure `CUDA_DEVICE_ORDER=PCI_BUS_ID` in the
  launch environment when selecting devices. CUDA GPU UUIDs are also
  supported through the NVIDIA driver's procfs inventory.
- Ascend uses the driver's `libdcmi.so` to map logical IDs to PCI addresses.
  Keep the visibility list in driver-supported order. For a custom rank
  permutation, supply the actual worker order separately with `--devices`.
- `--devices` accepts an ordered list of host IDs, NVIDIA GPU UUIDs or
  PCI addresses such as `0000:85:00.0`. It describes the mapping for CPU
  placement only. It does not change which device the framework opens.
  If PCI discovery is unavailable, `--device-count N` uses the host's total
  slot count and numeric host IDs without locality hints. A container that
  renumbers every assigned device to zero needs a host mapping from the
  scheduler to separate jobs.

## Controls and fallback

| Policy | Behavior |
| --- | --- |
| `auto` | Balance capacity and locality. Inherit the existing CPU mask with a diagnostic if implicit discovery fails. |
| `local` | Place every slot on its reported NUMA node. Fail if a slot lacks local cores. |
| `balanced` | Distribute slots by allowed core count without preferring PCI proximity. |
| `inherit` | Skip discovery and binding. Use for a control run or an already pinned scheduler job. |

Explicit invalid placement arguments and failures to apply or verify the
CPU mask stop the launch. Check the dry run on a new host. Compare step
times for the real workload with `--policy inherit` before enabling a
deployment default. CPU-heavy optimizers and small transfers can favor
different policies. The launcher does not run a benchmark at startup.

Run the CPU-only regression suite with
`python3 -B tests/test_worker_affinity.py` or `ctest -R test_worker_affinity`.
