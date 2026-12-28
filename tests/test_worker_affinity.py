"""CPU-only tests for the Linux worker launcher."""

import ctypes
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import infinirt_bind as bind


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


class TopologyTest(unittest.TestCase):
    def test_allowed_siblings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "node/node0/cpulist", "0-1,4-5\n")
            write(root / "node/node1/cpulist", "\n")
            write(root / "node/node3/cpulist", "2-3,6-7")
            for cpu in range(8):
                write(
                    root / f"cpu/cpu{cpu}/topology/thread_siblings_list",
                    f"{cpu % 4},{cpu % 4 + 4}",
                )
            self.assertEqual(
                bind.host_cores({1, 2, 4, 5, 6}, root), {0: [1, 4], 3: [2]}
            )

    def test_pci_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for slot, vendor, kind in [
                (1, "19e5", "0300"),
                (2, "10de", "0604"),
                (3, "10de", "0302"),
            ]:
                dev = root / f"0000:0{slot}:00.0"
                write(dev / "vendor", vendor)
                write(dev / "class", kind + "00")
            self.assertEqual(bind.accelerators(root), {"0000:03:00.0": -1})
            write(root / "0000:02:00.0/vendor", "9999")
            write(root / "0000:02:00.0/class", "038000")
            with self.assertRaises(ValueError):
                bind.accelerators(root)

    @mock.patch("ctypes.CDLL")
    def test_ascend_logical_order(self, lib):
        dcmi = lib.return_value
        dcmi.dcmi_init.return_value = 0

        def resolve(card, chip, index):
            ctypes.cast(chip, ctypes.POINTER(ctypes.c_int))[0] = index
            return 0

        def pcie(card, chip, info):
            ctypes.cast(info, ctypes.POINTER(ctypes.c_uint))[5] = 9 - chip.value
            return 0

        dcmi.dcmi_get_card_id_device_id_from_logicid.side_effect = resolve
        dcmi.dcmi_get_device_pcie_info.side_effect = pcie
        pci = {"0000:08:00.0": 2, "0000:09:00.0": 1}
        self.assertEqual(list(bind.ascend_order(pci).values()), [1, 2])
        logical = bind.ascend_order(dict.fromkeys(pci, 0))
        args = SimpleNamespace(
            device_count=None, devices=None, dry_run=True, policy="auto"
        )
        with (
            mock.patch.object(bind, "accelerators", return_value=logical),
            mock.patch.object(
                os, "sched_getaffinity", create=True, return_value=set(range(8))
            ),
            mock.patch.object(bind, "host_cores", return_value={0: list(range(8))}),
        ):
            result = bind.plan_worker(args, {"ASCEND_RT_VISIBLE_DEVICES": "0,1"})
            self.assertEqual(
                [w["cpus"] for w in result["workers"]], [[4, 5, 6, 7], [0, 1, 2, 3]]
            )
            args.devices = "0000:08:00.0"
            self.assertEqual(bind.plan_worker(args, {})["cpus"], [0, 1, 2, 3])
        pci["0001:09:00.0"] = 0
        with self.assertRaises(ValueError):
            bind.ascend_order(pci)

    def test_visible_ids(self):
        pci = {"0000:08:00.0": 2, "0000:09:00.0": 1}
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            for i, bdf in enumerate(pci):
                write(proc / bdf / "information", f"GPU UUID: GPU-abcdef{i}\n")
            self.assertEqual(
                bind.visible_devices("GPU-abcdef1,0000:08:00.0", {}, pci, proc), [1, 0]
            )
            for bad in ("gpu-abcdef", "-1", "", "0,0", "0,0000:08:00.0", "1 2"):
                with self.assertRaises(ValueError):
                    bind.visible_devices(bad, {}, pci, proc)
        env = {"HIP_VISIBLE_DEVICES": "1, 0", "CUDA_VISIBLE_DEVICES": "1,0"}
        self.assertEqual(bind.visible_devices(None, env, pci), [1, 0])
        env["CUDA_VISIBLE_DEVICES"] = "0"
        with self.assertRaises(ValueError):
            bind.visible_devices(None, env, pci)


class PlacementTest(unittest.TestCase):
    def test_local_demand_breaks_capacity_ties(self):
        cores = {0: list(range(4)), 1: list(range(4, 8))}
        self.assertEqual(bind.partition(cores, [1], "auto")[0], cores[1])
        self.assertEqual(bind.partition(cores, [1], "balanced")[0], cores[0])
        self.assertEqual(
            bind.partition(cores, [1, 0, 1], "auto"),
            {0: [4, 5], 1: [0, 1, 2, 3], 2: [6, 7]},
        )

    def test_locality_and_capacity(self):
        cores = {0: [1, 3], 2: [4, 6, 8, 10, 12, 14]}
        auto = bind.partition(cores, [0, 0, 2, -1], "auto")
        self.assertEqual(auto[0], [1, 3])
        self.assertEqual(auto[2], [4, 6])
        self.assertEqual(
            sorted(itertools.chain.from_iterable(auto.values())),
            [1, 3, 4, 6, 8, 10, 12, 14],
        )
        self.assertEqual(bind.partition(cores, [0, 0], "local"), {0: [1], 1: [3]})
        self.assertEqual(bind.partition(cores, [2] * 4, "balanced")[0], [1, 3])
        for nodes, policy in [([0] * 3, "local"), ([1], "local"), ([0] * 9, "auto")]:
            with self.assertRaises(ValueError):
                bind.partition(cores, nodes, policy)

    def setUp(self):
        self.args = SimpleNamespace(
            devices=None, device_count=None, policy="auto", dry_run=False
        )
        for patch in (
            mock.patch.object(
                bind, "accelerators", return_value={str(i): i % 2 for i in range(8)}
            ),
            mock.patch.object(
                bind,
                "host_cores",
                return_value={0: list(range(17)), 1: list(range(17, 32))},
            ),
            mock.patch.object(
                os, "sched_getaffinity", create=True, return_value=set(range(32))
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_all_eight_device_subsets(self):
        seen = {}
        for size in range(1, 9):
            for group in itertools.combinations(range(8), size):
                for order in (group, group[::-1]):
                    env = {
                        "CUDA_VISIBLE_DEVICES": ",".join(map(str, order)),
                        "LOCAL_WORLD_SIZE": str(size),
                    }
                    for rank, slot in enumerate(order):
                        env["LOCAL_RANK"] = str(rank)
                        result = bind.plan_worker(self.args, env)
                        self.assertEqual(result["slot"], slot)
                        self.assertEqual(
                            seen.setdefault(slot, result["cpus"]), result["cpus"]
                        )
        self.assertEqual(
            sorted(itertools.chain.from_iterable(seen.values())), list(range(32))
        )

    def test_one_device_per_worker_and_strict_ranks(self):
        env = {"LOCAL_RANK": "3", "LOCAL_WORLD_SIZE": "8", "MLU_VISIBLE_DEVICES": "6"}
        self.assertEqual(bind.plan_worker(self.args, env)["slot"], 6)
        for mask in ["6,5", "8"]:
            env["MLU_VISIBLE_DEVICES"] = mask
            with self.assertRaises(ValueError):
                bind.plan_worker(self.args, env)
        with self.assertRaises(ValueError):
            bind.plan_worker(self.args, {})
        with self.assertRaises(ValueError):
            bind.plan_worker(self.args, {"LOCAL_RANK": "-1"})

    def test_dry_run_unknown_mask(self):
        env = mock.patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "-1"}, clear=True)
        with env, redirect_stdout(io.StringIO()) as output:
            bind.main(["--dry-run"])
        self.assertEqual(json.loads(output.getvalue())["policy"], "inherit")


@unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux CPU affinity required")
class ExecTest(unittest.TestCase):
    def test_explicit_inherit_survives_runtime_initialization(self):
        env = dict(os.environ, INFINIRT_CPU_AFFINITY="auto")
        child = subprocess.check_output(
            [
                sys.executable,
                "-B",
                bind.__file__,
                "--policy",
                "inherit",
                "--",
                sys.executable,
                "-c",
                "import os; print(os.environ['INFINIRT_CPU_AFFINITY'])",
            ],
            env=env,
        )
        self.assertEqual(child.strip(), b"inherit")

    def test_exec_argv_and_affinity(self):
        allowed = os.sched_getaffinity(0)
        env = dict(
            os.environ, LOCAL_RANK="0", LOCAL_WORLD_SIZE="1", OMP_NUM_THREADS="3"
        )
        command = [
            sys.executable,
            "-B",
            bind.__file__,
            "--device-count",
            "1",
            "--devices",
            "0",
        ]
        source = "import json,os,sys; print(json.dumps([sorted(os.sched_getaffinity(0)),sys.argv[1:],os.environ['OMP_NUM_THREADS']]))"
        expected = json.loads(subprocess.check_output(command + ["--dry-run"], env=env))
        child = subprocess.check_output(
            command + ["--", sys.executable, "-c", source, "--flag", "x y"], env=env
        )
        self.assertEqual(json.loads(child), [expected["cpus"], ["--flag", "x y"], "3"])
        self.assertTrue(set(expected["cpus"]) <= allowed)
        self.assertEqual(os.sched_getaffinity(0), allowed)


if __name__ == "__main__":
    unittest.main()
