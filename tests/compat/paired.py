"""Run from the isolated checkout used by run_frameworks.sh. Each sample starts a new process."""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
N, T95 = 8, 1.894579  # Fixed pair count and one-sided t(.95, N - 1).
OUT = ROOT / "evidence"


def driver_paths(driver):
    paths = [
        Path(line) for line in driver.with_suffix(".paths").read_text().splitlines()
    ]
    if len(paths) != 2 or any(not p.is_absolute() or not p.is_dir() for p in paths):
        raise ValueError(f"Invalid library directories for {driver}")
    return paths


def mapped_runtime(deps, expected):
    mappings = [
        line.strip()
        for line in deps.splitlines()
        if re.match(r"\s*(?:/(?:.*/)?)?libinfinirt\.so(?:\.\d+)*\s", line)
    ]
    if len(mappings) != 1:
        raise RuntimeError(f"Expected one InfiniRT mapping, got {mappings}")
    match = re.fullmatch(
        r"libinfinirt\.so\s+=>\s+(.+?)\s+\(0x[\da-fA-F]+\)", mappings[0]
    )
    if not match:
        raise RuntimeError(f"Invalid InfiniRT mapping: {mappings[0]}")
    actual = Path(match[1])
    if not actual.is_absolute() or not actual.is_file():
        raise RuntimeError(f"Invalid InfiniRT path: {actual}")
    actual = actual.resolve(strict=True)
    if actual != expected.resolve(strict=True):
        raise RuntimeError(f"Wrong InfiniRT: {actual}, expected {expected}")
    return str(actual)


def check_loaded(output, mapped):
    paths = [line[8:] for line in output.splitlines() if line.startswith("RUNTIME ")]
    if len(paths) != 1 or Path(paths[0]).resolve(strict=True) != Path(mapped):
        raise RuntimeError(f"Expected only {mapped}, got {paths}")


def sample(case, group, index, item):
    name = f"{item}-{index}-{group}"
    orig = group == "A"
    binary = "A" if group != "C" else "C"
    python = sys.executable
    env = {
        "HOME": os.environ["HOME"],
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "LANG": "C.UTF-8",
    }
    # Preserve scheduler masks, including an intentionally empty mask.
    for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDART_LIBRARY"):
        if key in os.environ:
            env[key] = os.environ[key]
    if case in ("eager", "graph"):
        python = os.environ["LM_PYTHON"]
        site = Path(os.environ["LM_SITE"])
        rt = site / "infinilm/_lib" if orig else ROOT / "final/lib"
        env["PYTHONPATH"] = str(site)
        env["EXPECT_RT"] = str(rt / "libinfinirt.so")
        paths = [rt]
        command = [python, "-B", str(HERE / "qwen.py"), os.environ["QWEN_MODEL"], case]
    else:
        rt = ROOT / (f"rt-{case}/lib" if orig else "final/lib")
        driver = ROOT / f"{case}-{binary}-bench"
        paths = [rt, *driver_paths(driver)]
        command = [str(driver), "100000"]
    CUDA = Path(os.environ["CUDA_HOME"])
    NCCL = Path(os.environ["NCCL_HOME"])
    env["LD_LIBRARY_PATH"] = ":".join(map(str, paths + [CUDA / "lib64", NCCL / "lib"]))
    with (OUT / f"{name}.log").open("w") as log:

        def run(cmd):
            p = subprocess.run(
                cmd,
                env=env,
                check=False,  # Persist diagnostics before checking the exit code.
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=180,
            )
            print(p.stdout, file=log, flush=True)
            p.check_returncode()
            return p.stdout

        # The child environment is built from scratch above. Sites can
        # additionally supply their own checker without editing this driver.
        checker = ROOT / "check_env.py"
        if checker.is_file():
            run([python, "-ISB", str(checker)])
        if case in ("it", "lm"):
            deps = run(["ldd", command[0]])
            mapped = mapped_runtime(deps, rt / "libinfinirt.so")
            audit = run([command[0], "0"])
            check_loaded(audit, mapped)
            if "16 changing-input replays passed" not in audit:
                raise RuntimeError("replay audit missing")
        result = run(command)
        if case in ("it", "lm"):
            check_loaded(result, mapped)
    device = None
    for line in result.splitlines():
        if line.startswith("DEVICE "):
            _, pci, driver, runtime = line.split()
            device = {"pci": pci, "driver": int(driver), "runtime": int(runtime)}
        if line.startswith(("JSON ", "RESULT ")) and not device:
            raise RuntimeError(f"{name}: missing device metadata")
        if case in ("eager", "graph") and line.startswith("JSON "):
            return {**json.loads(line[5:]), "device": device}
        if case in ("it", "lm") and line.startswith("RESULT "):
            _, us, cold, warm, used = line.split()
            return {
                "device": device,
                "path": mapped,
                "us": float(us),
                "load": float(cold) / 1e6,
                "warm": float(warm) / 1e6,
                "used": int(used),
            }
    raise RuntimeError(name)


def compare(case, candidate):
    rows = []
    reference = None
    for i in range(N):
        order = ["A", candidate] if i % 2 == 0 else [candidate, "A"]
        row = {g: sample(case, g, i + 1, f"{case}-{candidate}") for g in order}
        expected = rows[0]["A"]["device"] if rows else row["A"]["device"]
        if any(row[g]["device"] != expected for g in order):
            raise RuntimeError("CUDA device or version mismatch")
        if case in ("eager", "graph"):
            for g in order:
                tokens = row[g].get("tokens")
                if not isinstance(tokens, list) or len(tokens) != 32:
                    raise RuntimeError(f"{case} pair {i + 1} {g}: expected 32 tokens")
                if reference is None:
                    reference = tokens
                elif tokens != reference:
                    raise RuntimeError("token mismatch")
        if not all(0 < row[g]["us"] < math.inf for g in order):
            raise ValueError(f"{case}: invalid timing in pair {i + 1}")
        row["ratio"] = row["A"]["us"] / row[candidate]["us"]
        rows.append(row)
        print(case, candidate, i + 1, row["ratio"], flush=True)
    sample_ratios = [r["ratio"] for r in rows]
    mean = statistics.mean(sample_ratios)
    sd = statistics.stdev(sample_ratios)
    lower = mean - T95 * sd / math.sqrt(N)
    summary = {
        "case": case,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "candidate": candidate,
        "mean": mean,
        "sd": sd,
        "lower95": lower,
        "qualified": mean >= 1 and lower >= 0.99,
        "rounds": rows,
    }
    (OUT / f"{case}-{candidate}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases",
        nargs="+",
        choices=("lm-B", "lm-C", "it-B", "it-C", "eager-B", "graph-B"),
    )
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument(
        "--strict",
        action="store_true",
        help="require mean >= 1 and one-sided 95%% lower bound >= 0.99",
    )
    gate.add_argument(
        "--min-mean",
        type=float,
        help="require each paired mean to reach this throughput ratio",
    )
    args = parser.parse_args(argv)
    if args.min_mean is not None and not (0 < args.min_mean < math.inf):
        parser.error("--min-mean must be finite and positive")
    OUT.mkdir(exist_ok=True)
    failures = []
    for item in args.cases:
        result = compare(*item.split("-"))
        if (args.strict and not result["qualified"]) or (
            args.min_mean is not None and result["mean"] < args.min_mean
        ):
            failures.append(item)
    if failures:
        sys.exit("Performance check failed for " + ", ".join(failures))


if __name__ == "__main__":
    main()
