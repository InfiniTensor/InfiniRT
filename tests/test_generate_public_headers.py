"""Regression tests for the generated IsDeviceSynchronizeSupported dispatch.

The capability query must agree with the DeviceSynchronize dispatch:
backends that declare DeviceSynchronize report their
kDeviceSynchronizeSupported marker (or true when the marker is absent),
and backends without the declaration report false instead of
optimistically defaulting to true.

Run with: ctest (registered as test_generate_public_headers) or
python3 tests/test_generate_public_headers.py -v
"""

import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

import generate_public_headers as gen


def _write_runtime_header(source_root, device, body):
    header = gen._runtime_header_for_device(source_root, device)
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text(body, encoding="utf-8")


_DECLARED_BODY = "static Error DeviceSynchronize() { return kSuccess; }"
_DECLARED_WITH_MARKER_BODY = (
    "static Error DeviceSynchronize();\n"
    "static constexpr bool kDeviceSynchronizeSupported = false;"
)
_UNDECLARED_BODY = "static Error Malloc(void** ptr, std::size_t size);"

# A stand-in backend without a DeviceSynchronize declaration, standing for
# any future backend that has not implemented the function yet.
_FICTIONAL_DEVICE_HEADERS = {
    "fictional": (
        ("fictional", "data_type_.h", "native/fictional/data_type_.h"),
        ("fictional", "device_.h", "native/fictional/device_.h"),
        ("fictional", "runtime_.h", "native/fictional/runtime_.h"),
    ),
}


def _scenarios(*entries):
    """entries: (device, declares DeviceSynchronize, has marker) tuples."""
    return entries


# Every backend known to the generator must stay in this matrix so a new
# backend cannot silently fall into the dispatch default branch.
_ALL_BACKEND_SCENARIOS = _scenarios(
    ("cpu", True, False),
    ("nvidia", True, False),
    ("iluvatar", True, False),
    ("hygon", True, False),
    ("thead", True, False),
    ("metax", True, False),
    ("mars", True, False),
    ("moore", True, False),
    ("cambricon", True, False),
    ("ascend", True, False),
    ("kunlun", True, True),
    ("fictional", False, False),
)


class DeviceSynchronizeSupportTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.source_root = pathlib.Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_switch_devices_in_same_build(self):
        output = self.source_root / "include"
        root = pathlib.Path(gen.__file__).resolve().parent.parent
        args = [
            "generate",
            "--output-dir",
            str(output),
            "--source-output",
            str(self.source_root / "runtime.cc"),
            "--runtime-header",
            str(root / "src/runtime.h"),
            "--devices",
            "cpu",
        ]
        with mock.patch.object(sys, "argv", args + ["nvidia"]):
            gen.main()
        marker = output / "infini/rt/nvidia/unrelated.h"
        marker.touch()
        with mock.patch.object(sys, "argv", args):
            gen.main()
        self.assertTrue(marker.exists())
        self.assertTrue((output / "infini/rt/cpu/runtime_.h").exists())
        self.assertFalse((output / "infini/rt/nvidia/runtime_.h").exists())
        self.assertFalse(
            (output / gen._DETAIL_PREFIX / "native/cuda/nvidia/runtime_.h").exists()
        )

    def test_reconfigured_tree_matches_clean_generation(self):
        root = pathlib.Path(gen.__file__).resolve().parent.parent

        def generate(output, devices):
            args = [
                "generate",
                "--output-dir",
                str(output),
                "--source-output",
                str(self.source_root / "runtime.cc"),
                "--runtime-header",
                str(root / "src/runtime.h"),
                "--devices",
                *devices,
            ]
            with mock.patch.object(sys, "argv", args):
                gen.main()
            return {
                p.relative_to(output): p.read_bytes()
                for p in output.rglob("*")
                if p.is_file()
            }

        reused = self.source_root / "reused"
        generate(reused, ["cpu", "nvidia"])
        marker = reused / gen._DETAIL_PREFIX / "native/cuda/unrelated.h"
        marker.touch()
        for device in ("mars", "cpu", "nvidia", "cpu"):
            devices = ["cpu"] if device == "cpu" else ["cpu", device]
            actual = generate(reused, devices)
            self.assertEqual(actual.pop(marker.relative_to(reused)), b"")
            with tempfile.TemporaryDirectory() as clean:
                self.assertEqual(actual, generate(pathlib.Path(clean), devices))

    def _dispatch_for_scenarios(self, scenarios):
        """scenarios: (device, declares_sync, has_marker) tuples."""
        with mock.patch.dict(gen._DEVICE_HEADERS, _FICTIONAL_DEVICE_HEADERS):
            with mock.patch.dict(
                gen._DEVICE_TYPES,
                {"fictional": "Device::Type::kFictional"},
            ):
                for device, declares_sync, has_marker in scenarios:
                    if declares_sync:
                        body = (
                            _DECLARED_WITH_MARKER_BODY if has_marker else _DECLARED_BODY
                        )
                    else:
                        body = _UNDECLARED_BODY
                    _write_runtime_header(self.source_root, device, body)
                devices = tuple(device for device, _, _ in scenarios)
                output = pathlib.Path(self._tmp.name) / "dispatch.cc"
                gen._write_runtime_dispatch(output, self.source_root, devices)
            return output.read_text(encoding="utf-8")

    def _sync_dispatch(self, source):
        start = source.index("bool IsDeviceSynchronizeSupported()")
        return source[start : source.index("}", source.index("default:", start)) + 1]

    def _assert_case(self, dispatch, device, expected_return):
        self.assertIn(
            f"case {gen._DEVICE_TYPES[device]}:\n      return {expected_return};",
            dispatch,
        )

    def test_every_backend_matches_its_capability(self):
        source = self._dispatch_for_scenarios(_ALL_BACKEND_SCENARIOS)
        dispatch = self._sync_dispatch(source)
        for device, declares_sync, has_marker in _ALL_BACKEND_SCENARIOS:
            if not declares_sync:
                continue
            expected = (
                f"Runtime<{gen._DEVICE_TYPES[device]}>::kDeviceSynchronizeSupported"
                if has_marker
                else "true"
            )
            self._assert_case(dispatch, device, expected)
        self.assertIn("default:\n      return false;", dispatch)

    def test_undeclared_backend_falls_to_unsupported_default(self):
        source = self._dispatch_for_scenarios(_ALL_BACKEND_SCENARIOS)
        dispatch = self._sync_dispatch(source)
        # No case may be generated for a backend without the declaration,
        # so it reports unsupported through the default branch.
        self.assertNotIn("case Device::Type::kFictional:", dispatch)
        self.assertIn("default:\n      return false;", dispatch)

    def test_matrix_covers_every_known_backend(self):
        self.assertEqual(
            {device for device, _, _ in _ALL_BACKEND_SCENARIOS} - {"fictional"},
            set(gen._DEVICE_HEADERS),
        )

    def test_backend_without_marker_reports_supported(self):
        # A declared backend defining no marker must not be swallowed by the
        # default: it gets an explicit `return true` case.
        source = self._dispatch_for_scenarios(
            (("kunlun", True, False), ("fictional", False, False))
        )
        dispatch = self._sync_dispatch(source)
        self.assertIn("case Device::Type::kKunlun:\n      return true;", dispatch)
        self.assertNotIn("kDeviceSynchronizeSupported", dispatch)
        self.assertIn("default:\n      return false;", dispatch)

    def test_marked_backend_reports_its_marker_value(self):
        source = self._dispatch_for_scenarios(
            (("kunlun", True, True), ("fictional", False, False))
        )
        dispatch = self._sync_dispatch(source)
        self.assertIn(
            "case Device::Type::kKunlun:\n"
            "      return Runtime<Device::Type::kKunlun>::"
            "kDeviceSynchronizeSupported;",
            dispatch,
        )
        self.assertIn("default:\n      return false;", dispatch)

    def test_undeclared_backend_case_count(self):
        source = self._dispatch_for_scenarios(_ALL_BACKEND_SCENARIOS)
        dispatch = self._sync_dispatch(source)
        declared = sum(1 for _, declares, _ in _ALL_BACKEND_SCENARIOS if declares)
        self.assertEqual(dispatch.count("case Device::Type::"), declared)


if __name__ == "__main__":
    unittest.main()
