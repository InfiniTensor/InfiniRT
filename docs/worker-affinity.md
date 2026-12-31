# CPU affinity for Linux workers

## Default placement

Launch the application normally. On Linux the first successful call to
`infini::rt::runtime::SetDevice` for an accelerator tries to bind the calling
thread to a group of physical CPU cores. No launcher, rank environment,
benchmark or extra warmup is required. Set the policy before starting the
process. Each thread makes a single placement decision.

| `INFINIRT_CPU_AFFINITY` | Runtime behavior |
| --- | --- |
| Unset or `auto` | Use the selected device's PCI address and Linux CPU topology. |
| `inherit` or `off` | Preserve the scheduler's mask and skip discovery. |
| Any other value | Leave the thread unchanged. |

The runtime asks the backend for the PCI address of the selected visible
ordinal. NVIDIA, Hygon, MetaX and Cambricon use the SDK's PCI query. Ascend
translates the user device ID to a logical ID before querying the driver
HAL. Visibility remapping stays with the driver. The host inventory includes
hidden devices of the same PCI vendor and class in PCI address order.
Partitioning uses one hardware thread per physical core and balances slots
by NUMA capacity. Capacity ties favor nodes with unmet local device
demand. Separate jobs need the same host inventory and distinct devices
for disjoint placement.

- Before narrowing the mask, the runtime requires an exact match with
  the CPU IDs in `/sys/devices/system/cpu/online`. If the list is missing
  or malformed, the calling thread keeps its original mask.
- A restricted CPU mask, missing PCI information, insufficient cores,
  unsupported systems and failed affinity calls leave placement to the
  scheduler. Placement never changes the device operation's return status.
- A failed device selection leaves the first placement attempt available.
  Selecting the same device again does no additional topology or timing
  work. On an explicit switch to another accelerator the runtime tries to
  restore the initial mask if it still owns the current one, then stops
  binding this thread. Temporary `DeviceGuard` scopes and internal context
  recovery bypass placement.
- CPU selection, loading the library, querying a device and direct vendor
  calls do not initiate placement. Applications using only an implicit
  default device can select it explicitly once from each compute thread.
- Existing sibling threads keep their masks. New Linux threads inherit the
  creator's mask. For a multi-device thread pool, create the workers from
  an unrestricted controller before they select their devices. Use
  `inherit` for externally managed placement or for the explicit warmup
  API below.

For example, compare a normal invocation with
`INFINIRT_CPU_AFFINITY=inherit ./application` using the same device
visibility and workload. Inspect the worker's `Cpus_allowed_list` in
`/proc/<pid>/task/<tid>/status` after device selection.

## Select a policy during normal warmup

Include `<infini/rt/worker_affinity.h>` and link `InfiniRT::infinirt`.
Create one scope on the controller after worker initialization and before
the comparable part of warmup. The application supplies the following data.

- `workers` lists each dedicated compute thread's Linux TID and physical
  slot. Record the TID inside the worker. Exclude control, I/O and collective
  helper threads. Do not pass a process-local rank as a physical slot when
  device visibility is remapped.
- `slot_nodes` lists the NUMA node for every slot in host inventory order.
  Use the device's PCI NUMA node when available and `-1` for unknown
  locality. Include unoccupied slots so subsets and concurrent processes
  get the same partition. Skip selection if the slot mapping is ambiguous.
- `signature` is a nonempty stable workload identifier. Include the model
  and software revisions, device identity, precision, shapes, batch size,
  execution mode, and local concurrency. Use a new signature for a new
  workload or when the external scheduler changes the allocation.
- `warmup_count` is the number of comparable timing windows already in the
  application. Exclude compilation, initial loading, lazy allocation and
  other tuning. A window may be one operation or a batch of operations.

```cpp
#include <infini/rt/worker_affinity.h>

using infini::rt::WorkerAffinity;

// The engine owns the workers and the timing boundaries.
WorkerAffinity placement(workers, slot_nodes, signature, warmup_count);
for (std::size_t i = 0; i < warmup_count; ++i) {
  const auto elapsed = engine.WarmupWindow();  // Completed work, in nanoseconds.
  if (placement.state() == WorkerAffinity::State::kSampling) {
    placement.Observe(elapsed);
  }
}
placement.Finish();  // Cancel an incomplete trial before serving requests.
engine.Serve();
if (!placement.Restore()) {
  engine.ReportAffinityChange();
}
```

The scope never submits work, reads a clock, calls a device fence or
modifies the device-selection path. Pass existing end-to-end timings as
`std::chrono::nanoseconds`. Keep initialization and measurement comparable
between the two policies. If the caller has no suitable timing boundaries,
pass zero to allow only a cache hit. Do not extend warmup to fill the budget.
Keep the scope alive through serving. No per-request calls are required.

### Selection and reuse

On a cache miss, fewer than eight windows leave scheduling unchanged.
Otherwise, the first eight windows follow `ABBA BAAB`. A uses the initial
CPU mask and B uses one hardware thread per allowed physical core, split by
the host inventory. Each adjacent pair contributes the fraction of time
saved relative to A. Select B only if all of these checks pass.

- At least three pairs save at least 1% each.
- Median saving is at least 2%.
- After clipping each pair to ±10%, both orders have positive savings
  and the average saving is at least 2%.
- Total elapsed time is lower with B.

These are noise filters for a short warmup, not a guarantee of improvement.
Use comparable inputs and a common window length. A nonpositive observation
or early `Finish()` cancels the trial without publishing a decision.

Both decisions are cached in process memory, up to 128 entries. The key
includes the signature, ordered worker slots, host NUMA inventory, allowed
CPU mask and physical core layout. A new scope validates the workers and
topology before reusing a decision. In-flight scopes keep their own result.
Concurrent trials for the same key keep the first published cache entry.
The cache has no disk files or cross-process dependencies.

### Ownership and fallback

Use the scope from one controller. Keep workers alive and quiescent during
construction, policy transitions and teardown. Do not share a worker
between scopes. Create the scope after any worker subprocess has started.
After forking a multithreaded process, exec before using this API.

The runtime only considers threads in the current process that share the
controller's initial mask. It rejects the controller itself, duplicate
threads or slots, out-of-range slots and hosts with too few physical cores.
Unsupported systems, unavailable Linux topology, and affinity masks larger
than the host `cpu_set_t` interface leave the scope unavailable.

On a failed transition, the runtime tries to restore every mask it owns.
It preserves masks changed by another scheduler. On a restoration failure,
`state()` returns `kRestoreFailed` and `policy()` returns `kUnknown`. Call
`Restore()` before destroying the worker pool to check the result and
handle any external changes. The destructor also attempts cleanup.

## Optional placement before process startup

Use the separate launcher only when placement is needed before application
initialization. Except for the opt-in `prebind` policy described below,
it sets `INFINIRT_CPU_AFFINITY=inherit` for the child,
including when `--policy inherit` is requested. This keeps the launcher's
decision in effect when the worker selects a device.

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

### Prebind with a verified slot mapping

Use `prebind` only in a dedicated single-device worker immediately before
executing the training command, before any framework imports or thread
pools. The scheduler or backend must verify device identities and provide
both ordered lists. Every worker gets the same two lists.

- `--slot-nodes` gives NUMA node IDs in full physical slot order.
- `--rank-slots` gives distinct zero-based physical slot indices in local
  rank order. Include all local ranks, even when each sees one device.
  Reordering or selecting a subset leaves each slot's partition unchanged.

```bash
infinirt-bind --policy prebind --slot-nodes "$NODES_CSV" \
    --rank-slots "$SLOTS_CSV" --verbose -- python train.py
```

The launcher uses `LOCAL_RANK` and checks `LOCAL_WORLD_SIZE` when present.
It uses the same capacity and locality partition as `auto` without device
discovery or visibility parsing. It preserves the original environment.
Use `--dry-run` for the current rank's plan.

A Python launcher can import `scripts/infinirt_bind.py` directly and call
`prebind_worker(slot_nodes, rank_slots, local_rank=rank)` with integer lists.
Only `applied=True` indicates a verified write. The result also records
`rank`, `slot`, `before`, planned `cpus`, measured `after` and a skip `reason`.
Fields unavailable at the point of a skip are `None`.

On non-Linux systems, existing CPU restrictions, multiple threads, a
non-`auto` runtime policy, unavailable topology or invalid mapping, prebind
skips placement and the original command proceeds. A denied write can
also proceed if the initial mask is verified unchanged. An uncertain or
unexpected readback raises `RuntimeError` and stops the launch. Do not
continue to exec in that case. The launcher never widens a mask to attempt
recovery.

### How the discovery policies place workers

1. Read the process's Linux CPU affinity and NUMA topology. Keep one allowed
   hardware thread per physical core.
2. Assign disjoint groups of cores to all accelerator slots on the host.
   The default `auto` policy distributes slots by available physical core
   count, honors PCI locality up to each node's capacity, then places the
   remaining slots on nodes with free capacity. When capacities tie,
   nodes with unmet local demand take precedence. For Ascend the launcher
   partitions in physical PCI order and maps the result back to logical IDs.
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

### Launcher device numbering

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

### Launcher controls and fallback

| Policy | Behavior |
| --- | --- |
| `auto` | Balance capacity and locality. Inherit the existing CPU mask with a diagnostic if implicit discovery fails. |
| `local` | Place every slot on its reported NUMA node. Fail if a slot lacks local cores. |
| `balanced` | Distribute slots by allowed core count without preferring PCI proximity. |
| `inherit` | Skip discovery and binding. Use for a control run or an already pinned scheduler job. |
| `prebind` | Use verified slot and rank mappings and preserve the runtime policy. See the skip conditions above. |

For discovery policies, explicit invalid placement arguments and failures to
apply or verify the CPU mask stop the launch. Check the dry run on a new
host. Compare step times for the real workload with `--policy inherit`
before enabling a deployment default. CPU-heavy optimizers and small transfers can favor
different policies. The launcher does not run a benchmark at startup.

Run the CPU-only regression suite with
`python3 -B tests/test_worker_affinity.py` or `ctest -R test_worker_affinity`.
