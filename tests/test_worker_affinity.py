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
from contextlib import redirect_stderr, redirect_stdout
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

    def test_empty_sibling_list_is_not_an_empty_numa_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "cpu/cpu0/topology/thread_siblings_list", "\n")
            with self.assertRaises(ValueError):
                bind.host_cores({0}, root)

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


class PrebindTest(unittest.TestCase):
    """Exercise the full sysfs path and simulate kernel affinity calls."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        write(self.root / "cpu/online", "0-3,8-11")
        write(self.root / "node/node0/cpulist", "0-1,8-9")
        write(self.root / "node/node3/cpulist", "2-3,10-11")
        for cpu in range(4):
            write(
                self.root / f"cpu/cpu{cpu}/topology/thread_siblings_list",
                f"{cpu},{cpu + 8}",
            )

        def start(patch):
            self.addCleanup(patch.stop)
            return patch.start()

        self.full = {0, 1, 2, 3, 8, 9, 10, 11}
        self.mask = self.full
        start(mock.patch.dict(os.environ, {"LOCAL_RANK": "0"}, clear=True))
        start(mock.patch.object(sys, "platform", "linux"))
        start(mock.patch.object(os, "sysconf", return_value=len(self.full)))
        self.tasks = start(mock.patch.object(os, "listdir", return_value=["1"]))
        self.get_mask = start(mock.patch.object(os, "sched_getaffinity", create=True))
        self.set_mask = start(mock.patch.object(os, "sched_setaffinity", create=True))
        self.get_mask.side_effect = lambda pid: self.mask
        self.set_mask.side_effect = lambda pid, cpus: setattr(self, "mask", set(cpus))
        original = bind._prebind_cores
        start(
            mock.patch.object(bind, "_prebind_cores", lambda a: original(a, self.root))
        )
        start(mock.patch.object(bind, "accelerators", side_effect=AssertionError))
        start(mock.patch.object(bind, "visible_devices", side_effect=AssertionError))

    def test_prebind_tie_uses_local_cores_by_default(self):
        write(self.root / "node/node1/cpulist", "\n")
        result = bind.prebind_worker([3], [0], dry_run=True)
        self.assertEqual(result["cpus"], [2, 3])
        self.set_mask.assert_not_called()

    def test_verified_rank_order_and_subsets(self):
        for group in ([1, 0], [1], [0, 1]):
            for rank, slot in enumerate(group):
                self.mask = self.full
                os.environ.update(
                    LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(len(group))
                )
                before = dict(os.environ)
                rec = bind.prebind_worker([0, 3], group, local_rank=rank)
                self.assertTrue(rec["applied"])
                self.assertEqual(rec["before"], sorted(self.full))
                self.assertEqual(rec["slot"], slot)
                self.assertEqual(rec["after"], [[0, 1], [2, 3]][slot])
                self.assertEqual(rec["cpus"], rec["after"])
                self.set_mask.assert_called_with(0, rec["cpus"])
                self.assertEqual(dict(os.environ), before)

    def test_bad_mapping_or_rank(self):
        for nodes, group in [
            (None, [0]),
            ([], [0]),
            ([0], []),
            ([0], [0, 0]),
            ([0], [-1]),
            ([0], [1]),
            ([0], [False]),
            ([0], "0"),
            ([0, -1], [0]),
            ([0, 9], [0]),
            ([0] * 5, [0]),
        ]:
            self.assertFalse(bind.prebind_worker(nodes, group)["applied"])
        self.assertFalse(bind.prebind_worker([0], [0], local_rank=1)["applied"])
        del os.environ["LOCAL_RANK"]
        self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        for env in (
            {"LOCAL_RANK": "x"},
            {"LOCAL_WORLD_SIZE": "2"},
            {"LOCAL_RANK": "1"},
        ):
            with mock.patch.dict(os.environ, env):
                rec = bind.prebind_worker([0], [0], local_rank=0)
                self.assertFalse(rec["applied"])
        self.set_mask.assert_not_called()

    def test_opt_out_and_non_linux(self):
        for policy in ("off", "inherit", "unknown"):
            with mock.patch.dict(os.environ, INFINIRT_CPU_AFFINITY=policy):
                self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        with mock.patch.object(sys, "platform", "darwin"):
            self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        self.get_mask.assert_not_called()
        self.set_mask.assert_not_called()

    def test_limits_and_races(self):
        for mask in (self.full - {0}, self.full - {0} | {4}):
            self.mask = mask
            self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        self.get_mask.side_effect = [self.full, {0}]
        self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        self.get_mask.side_effect = OSError("unavailable")
        self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        self.set_mask.assert_not_called()

    def test_missing_or_inconsistent_host_data(self):
        self.tasks.return_value = ["1", "2"]
        self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        self.tasks.return_value = ["1"]
        write(self.root / "cpu/cpu0/topology/thread_siblings_list", "2")
        self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        write(self.root / "cpu/cpu0/topology/thread_siblings_list", "0,8")
        write(self.root / "node/node0/cpulist", "0,8")
        self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        (self.root / "cpu/online").unlink()
        self.assertFalse(bind.prebind_worker([0], [0])["applied"])
        self.set_mask.assert_not_called()

    def test_denied_write_requires_unchanged_mask(self):
        self.set_mask.side_effect = PermissionError("denied")
        rec = bind.prebind_worker([0], [0])
        self.assertFalse(rec["applied"])
        self.assertEqual(rec["after"], sorted(self.full))
        self.get_mask.side_effect = [self.full, self.full, {0}]
        with self.assertRaises(RuntimeError):
            bind.prebind_worker([0], [0])

    @mock.patch.object(os, "execvp")
    def test_bad_readback_stops_exec(self, execute):
        for observed in ({2}, OSError("unavailable")):
            self.get_mask.side_effect = [self.full, self.full, observed]
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bind.main(
                    [
                        "--policy",
                        "prebind",
                        "--slot-nodes",
                        "0,3",
                        "--rank-slots",
                        "1",
                        "--",
                        "worker",
                    ]
                )
            self.set_mask.assert_called_once_with(0, [2, 3])
            self.set_mask.reset_mock()
        execute.assert_not_called()

    @mock.patch.object(os, "execvp")
    def test_negative_csv_skips_only_placement(self, execute):
        worker = ["worker", "--slot-nodes", "-1,0", "", "--rank-slots", "-2,3", "--"]
        for nodes, slots in [
            ("-1,0", "0,1"),
            ("0,3", "-1,0"),
            ("-1,0", "-1,0"),
            ("0,-1", "0,1"),
            ("0,3", "1,-1"),
        ]:
            for separator in (["--"], []):
                args = [
                    "--verbose",
                    "--slot-nodes",
                    nodes,
                    "--policy=prebind",
                    "--rank-slots",
                    slots,
                    *separator,
                    *worker,
                ]
                with redirect_stderr(io.StringIO()) as log:
                    bind.main(args)
                self.assertFalse(json.loads(log.getvalue())["applied"])
                execute.assert_called_once_with("worker", worker)
                execute.reset_mock()
        self.set_mask.assert_not_called()

    @mock.patch.object(os, "execvp")
    def test_missing_csv_does_not_consume_options_or_command(self, execute):
        for following in (["--rank-slots", "0"], ["--dry-run"], []):
            args = ["--policy", "prebind", "--slot-nodes", *following, "--", "worker"]
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                bind.main(args)
            self.assertEqual(exc.exception.code, 2)
        execute.assert_not_called()
        self.set_mask.assert_not_called()

    @mock.patch.object(os, "execvp")
    def test_cli_preserves_env_and_command(self, execute):
        args = ["--policy", "prebind", "--slot-nodes", "0,3", "--rank-slots", "1"]
        command = ["worker", "x y", "--flag"]
        before = dict(os.environ)
        with redirect_stdout(io.StringIO()) as output:
            bind.main(args + ["--dry-run"])
        self.assertEqual(json.loads(output.getvalue())["cpus"], [2, 3])
        execute.assert_not_called()
        self.set_mask.assert_not_called()
        with redirect_stderr(io.StringIO()):
            bind.main(args[:-1] + ["bad", "--", *command])
        self.set_mask.assert_not_called()
        execute.assert_called_once_with("worker", command)
        execute.reset_mock()
        bind.main(args + ["--", *command])
        execute.assert_called_once_with("worker", command)
        self.set_mask.assert_called_once_with(0, [2, 3])
        self.assertEqual(dict(os.environ), before)


class PrebindExecTest(unittest.TestCase):
    def test_real_exec_preserves_opt_out_and_argv(self):
        env = dict(os.environ, LOCAL_RANK="0", INFINIRT_CPU_AFFINITY="off")
        worker = [
            sys.executable,
            "-BS",
            "-c",
            (
                "import json,os,sys; print(json.dumps([os.getpid(), "
                "os.environ['INFINIRT_CPU_AFFINITY'], sys.argv[1:]]))"
            ),
            "--flag",
            "x y",
            "--rank-slots",
            "-1,0",
            "--slot-nodes",
            "-1,0",
        ]
        command = [
            sys.executable,
            "-BS",
            bind.__file__,
            "--policy",
            "prebind",
            "--slot-nodes",
            "-1,0",
            "--rank-slots",
            "-1,0",
            "--",
            *worker,
        ]
        with subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as proc:
            output, log = proc.communicate()
            self.assertEqual(proc.returncode, 0, log)
            self.assertFalse(json.loads(log)["applied"])
            self.assertEqual(json.loads(output), [proc.pid, "off", worker[4:]])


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
