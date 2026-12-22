"""Run a local preflight or a small, deterministic configuration D example."""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "1.1.08"


def check_environment():
    """Compare installed distributions with the tested Windows wheel set."""
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Create a virtual environment before running this check.")
    lock = ROOT / "requirements/core-win-py312.txt"
    mismatches = []
    for line in lock.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, required = line.split()[0].split("==")
        try:
            found = version(name)
        except PackageNotFoundError:
            found = "missing"
        if found != required:
            mismatches.append(f"{name} requires {required}, found {found}")
    for name in ("opencv-python", "opencv-python-headless", "opencv-contrib-python-headless"):
        try:
            version(name)
        except PackageNotFoundError:
            continue
        mismatches.append(f"{name} conflicts with opencv-contrib-python")
    if mismatches:
        raise RuntimeError("\n".join(mismatches))
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    if platform.python_version() != "3.12.10" or sys.platform != "win32":
        print("Warning: the reference platform is Windows x64 with CPython 3.12.10.")


def read_inputs():
    """Verify every file before using the case-sensitive IDs in the example."""
    inputs = {"host": {}, "logo": {}}
    with (ROOT / "data/manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            files = inputs[row["kind"]]
            key = row["id"]
            path = ROOT / row["path"]
            if key in files:
                raise ValueError(f"Duplicate input ID: {key}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch: {path}")
            files[key] = path
    if len(inputs["host"]) != 30 or set(inputs["logo"]) != {"cict", "ctu"}:
        raise ValueError("Expected 30 hosts and the two logo files.")
    return inputs


def doctor():
    check_environment()
    import cv2
    import numpy as np

    from models import ctf5
    from models import watermark_pipeline as codec

    config = json.loads((ROOT / "configs/paper_d.json").read_text(encoding="utf-8"))
    if (
        ctf5.NOISE_SEED != config["selection_noise_seed"]
        or codec.BENCHMARK_NOISE_SEED != config["evaluation_noise_seed"]
        or codec.COEFF_POS != [tuple(config["coefficient"])]
        or codec._roi_layout(config["watermark_side"] ** 2)[1] != config["roi_side"]
        or config["inner_ratio"] != 0
    ):
        raise ValueError("The protocol and codec constants disagree.")
    cv2.SIFT_create()
    sample = np.zeros((128, 128, 3), dtype=np.uint8)
    for extension in (".jpg", ".jp2"):
        ok, buffer = cv2.imencode(extension, sample)
        if not ok or cv2.imdecode(buffer, cv2.IMREAD_COLOR) is None:
            raise RuntimeError(f"OpenCV codec unavailable: {extension}")
    inputs = read_inputs()
    print("PASS  Dependencies, SIFT, JPEG, JPEG 2000, codec constants and 32 input hashes")
    return inputs, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["doctor", "smoke"])
    args = parser.parse_args()
    inputs, config = doctor()
    if args.command == "doctor":
        return

    from .example import run_pair

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "runs" / f"smoke_{stamp}"
    output.mkdir(parents=True)
    actual = {
        logo: run_pair(inputs["host"][HOST], path, config, output / logo)
        for logo, path in inputs["logo"].items()
    }
    (output / "metrics.json").write_text(json.dumps(actual, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output}")

    # Load expected values only after both independent searches and decodes finish.
    reference = json.loads((ROOT / "reference/smoke.json").read_text(encoding="utf-8"))
    differences = list(compare(actual, reference))
    if differences:
        raise ValueError("Regression differences:\n" + "\n".join(differences))
    print("PASS  Both logos match the saved example.")


def compare(actual, expected, key="result"):
    """Use a small absolute tolerance for scores and exact equality for discrete outputs."""
    if type(actual) is not type(expected):
        yield f"{key}: unexpected value type"
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            yield f"{key}: different keys {sorted(actual.keys() ^ expected.keys())}"
        for field in expected:
            if field in actual:
                yield from compare(actual[field], expected[field], f"{key}.{field}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            yield f"{key}: length mismatch"
        for index, (value, target) in enumerate(zip(actual, expected)):
            yield from compare(value, target, f"{key}[{index}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, abs_tol=1e-10, rel_tol=0):
            yield f"{key}: expected {expected}, got {actual}"
    elif actual != expected:
        yield f"{key}: expected {expected}, got {actual}"


if __name__ == "__main__":
    try:
        main()
    except (OSError, ImportError, ValueError, RuntimeError) as exc:
        sys.exit(f"Check failed: {exc}")
