"""Shared input, hashing and CSV helpers for the isolated study workspace."""

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch

import cv2
import numpy as np
import pywt
import scipy

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code_wtm01/code_wtm01"
REF = ROOT / "outputs/system_pair"
OUT = ROOT / "outputs/config_d_verification"
sys.path.insert(0, str(CODE))
from models import adaptive_affine, ctf5, watermark_pipeline as pipe

cv2.setNumThreads(1)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


read = load


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def manifest():
    """Combine input identities without importing saved strengths or quality measurements."""
    hosts = load(ROOT / "experiments/hosts.csv")
    marks = {
        r["id"]: r["sha256"] for r in load(CODE / "data/manifest.csv") if r["kind"] == "logo"
    }
    assert len(hosts) == 30 and set(marks) == {"cict", "ctu"}
    return [
        dict(row, watermark=logo, watermark_sha256=marks[logo])
        for row in hosts
        for logo in marks
    ]


def inputs(row):
    source = ROOT / row["source_path"]
    mark = CODE / "data/watermark" / (row["watermark"] + ".png")
    assert digest(source.read_bytes()) == row["source_sha256"]
    assert digest(mark.read_bytes()) == row["watermark_sha256"]
    return cv2.imread(str(source)), cv2.imread(str(mark), cv2.IMREAD_GRAYSCALE)


SEEDS = range(1001, 1006)


def catalog():
    from study_attacks import catalog as generate

    yield from generate()


# Shared dependencies imported explicitly by the study workers.
__all__ = [
    "Path",
    "ProcessPoolExecutor",
    "adaptive_affine",
    "argparse",
    "as_completed",
    "clock",
    "contextlib",
    "csv",
    "ctf5",
    "cv2",
    "hashlib",
    "io",
    "json",
    "np",
    "os",
    "patch",
    "pipe",
    "platform",
    "pywt",
    "scipy",
    "sys",
]
