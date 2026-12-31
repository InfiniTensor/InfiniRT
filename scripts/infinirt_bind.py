#!/usr/bin/env python3
"""Run a Linux worker on physical cores assigned to its visible accelerator."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

# Cover launchers that use CUDA-compatible SDKs as well.
_VISIBLE = (
    "CUDA",
    "HIP",
    "ROCR",
    "MACA",
    "ASCEND_RT",
    "ASCEND",
    "CNRT",
    "CN",
    "MLU",
    "CAMBRICON",
)


def cpu_list(text):
    """Expand a Linux cpulist such as 0-3,8,10-11."""
    if not text.strip():
        return set()
    result = set()
    for field in text.strip().split(","):
        first, _, last = field.partition("-")
        result.update(range(int(first), int(last or first) + 1))
    return result


def host_cores(allowed, root=Path("/sys/devices/system"), *, strict=False):
    """Keep one allowed hardware thread per core, grouped by NUMA node."""
    remaining = set(allowed)
    cores = {}
    nodes = sorted((root / "node").glob("node[0-9]*/cpulist"))
    pools = [(int(p.parent.name[4:]), cpu_list(p.read_text())) for p in nodes]
    if strict and sum(len(pool & allowed) for _, pool in pools) != len(allowed):
        raise ValueError("Missing or inconsistent NUMA CPU lists.")
    for node, pool in pools or [(0, allowed)]:
        for cpu in sorted(remaining & pool):
            if cpu not in remaining:
                continue
            path = root / "cpu" / f"cpu{cpu}" / "topology/thread_siblings_list"
            siblings = cpu_list(path.read_text())
            if cpu not in siblings or (
                strict and not (siblings & allowed) <= (pool & remaining)
            ):
                raise ValueError("Inconsistent CPU sibling list.")
            remaining.difference_update(siblings)
            cores.setdefault(node, []).append(cpu)
    if strict and remaining:
        raise ValueError("Incomplete NUMA coverage.")
    return cores


def ascend_order(pci):
    """Resolve Ascend logical IDs through the driver before starting the worker."""
    import ctypes as ct

    try:
        dcmi = ct.CDLL("libdcmi.so")
    except OSError:
        dcmi = ct.CDLL("/usr/local/Ascend/driver/lib64/driver/libdcmi.so")
    if dcmi.dcmi_init():
        raise ValueError("Cannot initialize DCMI.")

    # The original `dcmi_pcie_info` has four product IDs followed by
    # device, bus and function, without a PCI domain.
    order = {}
    for index in range(len(pci)):
        card, chip = ct.c_int(), ct.c_int()
        info = (ct.c_uint * 7)()
        if dcmi.dcmi_get_card_id_device_id_from_logicid(
            ct.byref(card), ct.byref(chip), index
        ) or dcmi.dcmi_get_device_pcie_info(card, chip, ct.byref(info)):
            raise ValueError("Cannot resolve Ascend logical device.")
        suffix = f":{info[5]:02x}:{info[4]:02x}.{info[6]}"
        matches = [addr for addr in pci if addr.endswith(suffix)]
        if len(matches) != 1 or matches[0] in order:
            raise ValueError("Ambiguous Ascend PCI address.")
        order[matches[0]] = pci[matches[0]]
    return order


def accelerators(root=Path("/sys/bus/pci/devices")):
    """Collect PCI locality hints without creating driver contexts."""
    devices = {}
    for pci in sorted(root.glob("*:*:*.*")):
        kind = int((pci / "class").read_text(), 16) >> 8
        if kind not in (0x0300, 0x0302, 0x0380, 0x0B40, 0x1200):
            continue
        vendor = int((pci / "vendor").read_text(), 16)
        # Skip management VGA controllers, PCI bridges and switches.
        if vendor not in (0x10DE, 0x1002, 0x1D94, 0x9999, 0xCABC, 0x19E5):
            continue
        if vendor == 0x19E5 and kind != 0x1200:
            continue
        node = pci / "numa_node"
        devices.setdefault(vendor, {})[pci.name] = (
            int(node.read_text()) if node.exists() else -1
        )
    if len(devices) > 1:
        raise ValueError("Ambiguous PCI inventory, supply `--device-count`.")
    if 0x19E5 in devices:
        return ascend_order(devices[0x19E5])
    return next(iter(devices.values()), {})


def visible_devices(devices, env, pci, proc=Path("/proc/driver/nvidia/gpus")):
    """Resolve a single ordered mask, including CUDA UUIDs and PCI addresses."""
    if devices is None:
        names = (f"{name}_VISIBLE_DEVICES" for name in _VISIBLE)
        masks = {
            ",".join(item.strip().lower() for item in env[k].split(","))
            for k in names
            if k in env
        }
        if not masks:
            return None
        if len(masks) != 1:
            raise ValueError("Conflicting visibility masks, supply `--devices`.")
        devices = masks.pop()
    slots = []
    for token in devices.lower().split(","):
        token = token.strip()
        if token.isdecimal():
            slots.append(int(token))
        elif token in pci:
            slots.append(list(pci).index(token))
        elif token.startswith("gpu-"):
            matches = []
            for index, address in enumerate(pci):
                info = (proc / address / "information").read_text()
                for line in info.splitlines():
                    key, _, value = line.partition(":")
                    if key.strip() == "GPU UUID" and value.strip().lower().startswith(
                        token
                    ):
                        matches.append(index)
            if len(matches) != 1:
                raise ValueError("Ambiguous or missing GPU UUID.")
            slots.extend(matches)
        else:
            raise ValueError("Unsupported visible device identifier.")
    if len(slots) != len(set(slots)):
        raise ValueError("Duplicate device identifiers.")
    return slots


def partition(cores, locality, policy):
    """Partition all physical slots, independent of the active subset and order."""
    if not cores or not locality:
        raise ValueError("Missing CPU or accelerator topology.")
    groups = {node: [] for node in sorted(cores)}
    if policy == "local":
        for slot, node in enumerate(locality):
            if node not in groups:
                raise ValueError("No allowed cores near device.")
            groups[node].append(slot)
    else:
        # Allocate slots in proportion to the number of available physical cores.
        quota = dict.fromkeys(groups, 0)
        demand = Counter(locality) if policy == "auto" else Counter()

        def score(node):
            return len(cores[node]) / (quota[node] + 1), demand[node] > quota[node]

        for _ in locality:
            best = max(groups, key=score)
            quota[best] += 1
        pending = []
        for slot, node in enumerate(locality):
            if policy == "auto" and quota.get(node, 0):
                groups[node].append(slot)
                quota[node] -= 1
            else:
                pending.append(slot)
        for node, count in quota.items():
            groups[node].extend(pending[:count])
            del pending[:count]
    plan = {}
    for node, slots in groups.items():
        size, count = len(cores[node]), len(slots)
        if size < count:
            raise ValueError("Insufficient physical cores for disjoint placement.")
        for i, slot in enumerate(slots):
            plan[slot] = cores[node][size * i // count : size * (i + 1) // count]
    return plan


def plan_worker(args, env):
    """Plan for the local worker only. Leave existing scheduler limits intact."""
    rank = int(env.get("LOCAL_RANK", "0"))
    if args.device_count is not None and not 0 < args.device_count <= (
        os.cpu_count() or 1
    ):
        raise ValueError(
            "Device count must be positive and cannot exceed the CPU count."
        )
    pci = {} if args.device_count is not None else accelerators()
    # DCMI enumerates logical IDs. Partition in the same PCI order as
    # SetDevice and map the resulting masks back to launcher IDs.
    physical = sorted(enumerate(pci), key=lambda item: item[1])
    locality = (
        [-1] * args.device_count
        if args.device_count is not None
        else [pci[address] for _, address in physical]
    )
    slots = visible_devices(args.devices, env, pci)
    if slots is None:
        slots = list(range(len(locality)))
    if not slots:
        raise ValueError("No accelerator inventory.")
    world = int(env.get("LOCAL_WORLD_SIZE", len(slots)))
    if not 0 <= rank < world:
        raise ValueError("Invalid local rank or local world size.")
    if not args.dry_run and world > 1 and "LOCAL_RANK" not in env:
        raise ValueError("Wrap each worker, or select a single device.")
    # Some schedulers expose just the assigned device to each worker.
    if len(slots) == 1 and world > 1:
        slot = slots[0]
    elif len(slots) >= world:
        slot = slots[rank]
    else:
        raise ValueError("Visible device list is shorter than the worker group.")
    if max(slots) >= len(locality):
        raise ValueError(
            "Visible device list does not match local workers or inventory."
        )
    allowed = os.sched_getaffinity(0)
    cores = host_cores(allowed)
    plan = partition(cores, locality, args.policy)
    if pci:
        plan = {logical: plan[i] for i, (logical, _) in enumerate(physical)}
    result = {"policy": args.policy, "rank": rank, "slot": slot, "cpus": plan[slot]}
    if args.dry_run:
        result["workers"] = [{"slot": s, "cpus": plan[s]} for s in slots[:world]]
    return result


def _prebind_cores(allowed, root=Path("/sys/devices/system")):
    """Only plan for a dedicated worker with the full online CPU set."""
    if len(os.listdir("/proc/self/task")) != 1:
        raise ValueError("Prebinding requires a single-threaded worker.")
    online = cpu_list((root / "cpu/online").read_text())
    if allowed != online or len(online) != os.sysconf("SC_NPROCESSORS_ONLN"):
        raise ValueError("Existing CPU restriction or inconsistent online CPU set.")
    return host_cores(allowed, root, strict=True)


def _index(text):
    if not text.strip().isdecimal():
        raise ValueError("Expected a nonnegative decimal index.")
    return int(text)


def _worker_slot(slot_nodes, rank_slots, local_rank):
    for values in (slot_nodes, rank_slots):
        if (
            not isinstance(values, (list, tuple))
            or not values
            or any(type(v) is not int or v < 0 for v in values)
        ):
            raise ValueError("Expected nonempty lists of nonnegative integers.")
    if len(set(rank_slots)) != len(rank_slots) or max(rank_slots) >= len(slot_nodes):
        raise ValueError("Duplicate or unknown physical slot.")

    env_rank = os.environ.get("LOCAL_RANK")
    if env_rank is not None:
        env_rank = _index(env_rank)
        if local_rank is None:
            local_rank = env_rank
    world = os.environ.get("LOCAL_WORLD_SIZE")
    if (
        type(local_rank) is not int
        or not 0 <= local_rank < len(rank_slots)
        or (env_rank is not None and local_rank != env_rank)
        or (world is not None and _index(world) != len(rank_slots))
    ):
        raise ValueError("Missing or inconsistent local worker identity.")
    return local_rank, rank_slots[local_rank]


def prebind_worker(slot_nodes, rank_slots, *, local_rank=None, dry_run=False):
    """Opt in just before exec in a dedicated, single-device rank process.

    Supply verified NUMA nodes in full host slot order and a slot per local
    rank. A skipped plan leaves the runtime policy intact. A RuntimeError
    means affinity cannot be verified and the worker must not proceed.
    """
    result = {
        "policy": "prebind",
        "applied": False,
        "reason": "",
        "rank": None,
        "slot": None,
        "before": None,
        "cpus": None,
        "after": None,
    }
    policy = os.environ.get("INFINIRT_CPU_AFFINITY", "auto")
    if sys.platform != "linux" or policy != "auto":
        result["reason"] = "Unsupported platform or explicit affinity policy."
        return result
    try:
        result["rank"], slot = _worker_slot(slot_nodes, rank_slots, local_rank)
        result["slot"] = slot
        get_mask = os.sched_getaffinity
        set_mask = os.sched_setaffinity
        allowed = get_mask(0)
        result["before"] = sorted(allowed)
        cores = _prebind_cores(allowed)
        if not set(slot_nodes) <= cores.keys():
            raise ValueError("Unknown NUMA node in physical slot inventory.")
        target = partition(cores, slot_nodes, "auto")[slot]
        if not target or not set(target) < allowed:
            raise ValueError("No narrower CPU mask available.")
        result["cpus"] = sorted(target)
        if dry_run:
            result["reason"] = "Dry run."
            return result
        if get_mask(0) != allowed:
            raise ValueError("CPU affinity changed before binding.")
    except (OSError, ValueError, AttributeError, NotImplementedError) as exc:
        result["reason"] = str(exc)
        return result

    # A scheduler may have changed the mask. Never widen it on failed readback.
    try:
        set_mask(0, target)
    except (OSError, NotImplementedError) as exc:
        result["reason"] = f"Cannot set CPU affinity: {exc}"
    try:
        result["after"] = sorted(get_mask(0))
    except (OSError, NotImplementedError) as exc:
        raise RuntimeError("Cannot verify CPU affinity after prebind.") from exc
    if result["reason"] and result["after"] == result["before"]:
        return result
    if result["reason"] or result["after"] != result["cpus"]:
        raise RuntimeError("Unexpected CPU affinity after prebind.")
    result["applied"] = True
    return result


def _indices(text):
    if text is None:
        return None
    try:
        return [_index(item) for item in text.split(",")]
    except ValueError:
        return None


def _launcher_args(argv):
    """Keep negative CSVs with their options, leaving the worker argv intact."""
    args = list(sys.argv[1:] if argv is None else argv)
    mappings = ("--slot-nodes", "--rank-slots")
    i = 0
    while i + 1 < len(args):
        option, value = args[i : i + 2]
        if option == "--" or value == "--" or not option.startswith("--"):
            break
        if (
            option in mappings
            and value.startswith("-")
            and value[1:2].isdecimal()
            and "," in value
        ):
            # `argparse` accepts `-1` as a value but treats `-1,0` as an option.
            args[i : i + 2] = [f"{option}={value}"]
        elif option in (*mappings, "--policy", "--devices", "--device-count"):
            i += 1
        i += 1
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--policy",
        choices=["auto", "local", "balanced", "inherit", "prebind"],
        default="auto",
    )
    parser.add_argument(
        "--slot-nodes", help="verified NUMA nodes in host slot order (CSV)"
    )
    parser.add_argument("--rank-slots", help="physical slots in local rank order (CSV)")
    parser.add_argument("--devices", help="ordered device IDs for placement only")
    parser.add_argument(
        "--device-count", type=int, help="total host slots, ignoring PCI hints"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print placement without binding or running",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="print placement to stderr"
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(_launcher_args(argv))
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command and not args.dry_run:
        parser.error("Supply the original worker command after `--`.")
    if args.policy == "prebind":
        if args.devices is not None or args.device_count is not None:
            parser.error("Prebind accepts only verified slot and rank mappings.")
        try:
            plan = prebind_worker(
                _indices(args.slot_nodes),
                _indices(args.rank_slots),
                dry_run=args.dry_run,
            )
        except RuntimeError as exc:
            parser.error(str(exc))
        if args.dry_run:
            print(json.dumps(plan))
            return
        if args.verbose or not plan["applied"]:
            print(json.dumps(plan), file=sys.stderr, flush=True)
        return os.execvp(command[0], command)
    if args.slot_nodes is not None or args.rank_slots is not None:
        parser.error("Slot and rank mappings require `--policy prebind`.")
    plan = {"policy": "inherit"}
    if args.policy != "inherit":
        try:
            plan = plan_worker(args, os.environ)
        except (OSError, ValueError, AttributeError) as exc:
            if (
                args.policy != "auto"
                or args.devices is not None
                or args.device_count is not None
            ):
                parser.error(str(exc))
            plan["reason"] = str(exc)
    if args.dry_run:
        print(json.dumps(plan))
        return
    if "cpus" in plan:
        cpus = set(plan["cpus"])
        try:
            os.sched_setaffinity(0, cpus)
            if os.sched_getaffinity(0) != cpus:
                parser.error("Kernel applied only a subset of the planned CPUs.")
        except OSError as exc:
            parser.error(str(exc))
    if args.verbose or "reason" in plan:
        print(json.dumps(plan), file=sys.stderr, flush=True)
    # Preserve an explicit launcher choice, including an inherited mask.
    os.environ["INFINIRT_CPU_AFFINITY"] = "inherit"
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
