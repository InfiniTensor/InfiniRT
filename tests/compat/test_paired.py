"""Run with python tests/compat/test_paired.py. No device is needed."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import paired

real_sample = paired.sample


def sample(case, group, index, item):
    return {"us": 99 if group == "A" else 100, "device": "same"}


class PerformanceGate(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.out = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(paired, "OUT", self.out))
        stack.enter_context(patch.object(paired, "sample", sample))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))

    def test_driver_paths(self):
        driver = self.out / "lm-A-bench"
        build = self.out / "custom build"
        build.mkdir()
        manifest = driver.with_suffix(".paths")
        manifest.write_text(f"{build}\n{self.out}\n")
        self.assertEqual(paired.driver_paths(driver), [build, self.out])
        manifest.write_text(f"{build}\n.\n")
        with self.assertRaises(ValueError):
            paired.driver_paths(driver)

    def test_child_device_selection(self):
        for mask in (None, "", "3,1", "GPU-example"):
            env = dict(
                HOME="/",
                CUDA_HOME="/",
                NCCL_HOME="/",
                LM_PYTHON="python",
                LM_SITE="/",
                QWEN_MODEL="/",
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
            )
            if mask is not None:
                env["CUDA_VISIBLE_DEVICES"] = mask
            result = subprocess.CompletedProcess(
                [], 0, 'DEVICE 00:01.0 12080 12040\nJSON {"us": 1}'
            )
            with patch.dict(os.environ, env, clear=True), patch.object(
                subprocess, "run", return_value=result
            ) as run:
                row = real_sample("graph", "B", 1, "probe")
                self.assertEqual(
                    row["device"],
                    {"pci": "00:01.0", "driver": 12080, "runtime": 12040},
                )
                child = run.call_args.kwargs["env"]
                self.assertEqual(child.get("CUDA_VISIBLE_DEVICES"), mask)
                self.assertEqual(child["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

    def test_changed_device_fails(self):
        def changed(case, group, index, item):
            return {"us": 100, "device": index}

        with patch.object(paired, "sample", changed), self.assertRaisesRegex(
            RuntimeError, "device or version mismatch"
        ):
            paired.main(["lm-B"])

    def test_report_and_tolerance(self):
        paired.main(["lm-B"])
        summary = json.loads((self.out / "lm-B.json").read_text())
        self.assertFalse(summary["qualified"])
        self.assertEqual(summary["mean"], 0.99)
        paired.main(["--min-mean", "0.99", "it-C"])

    def test_failures_keep_all_reports(self):
        for gate in (["--strict"], ["--min-mean", "1"]):
            with self.assertRaisesRegex(SystemExit, "lm-B, it-C"):
                paired.main([*gate, "lm-B", "it-C"])
            for name in ("lm-B", "it-C"):
                self.assertTrue((self.out / (name + ".json")).is_file())

    def test_invalid_samples_and_thresholds(self):
        for value in ("nan", "inf", "0", "-1"):
            with self.assertRaises(SystemExit) as error:
                paired.main(["--min-mean", value, "lm-B"])
            self.assertEqual(error.exception.code, 2)
            invalid = patch.object(
                paired, "sample", return_value={"us": float(value), "device": "same"}
            )
            with invalid, self.assertRaises(ValueError):
                paired.main(["lm-B"])

    def test_token_mismatch_fails_even_without_gate(self):
        def changed(case, group, index, item):
            return {"us": 100, "tokens": [index], "device": "same"}

        mismatch = self.assertRaisesRegex(RuntimeError, "token mismatch")
        with patch.object(paired, "sample", changed), mismatch:
            paired.main(["graph-B"])


if __name__ == "__main__":
    unittest.main()
