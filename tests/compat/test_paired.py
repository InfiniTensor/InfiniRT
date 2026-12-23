"""Run with python tests/compat/test_paired.py. No device is needed."""

import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import paired


def sample(case, group, index, item):
    return {"us": 99 if group == "A" else 100}


class PerformanceGate(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.out = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(paired, "OUT", self.out))
        stack.enter_context(patch.object(paired, "sample", sample))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))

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
            invalid = patch.object(paired, "sample", return_value={"us": float(value)})
            with invalid, self.assertRaises(ValueError):
                paired.main(["lm-B"])

    def test_token_mismatch_fails_even_without_gate(self):
        def changed(case, group, index, item):
            return {"us": 100, "tokens": [index]}

        mismatch = self.assertRaisesRegex(RuntimeError, "token mismatch")
        with patch.object(paired, "sample", changed), mismatch:
            paired.main(["graph-B"])


if __name__ == "__main__":
    unittest.main()
