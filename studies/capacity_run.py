"""Run the Table 5a image protocol with the same codec as the main study."""

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import cv2
import numpy as np
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code_wtm01" / "code_wtm01"
REF = ROOT / "reference" / "Table_5a"
OUT = ROOT / "outputs" / "capacity"
sys.path.insert(0, str(CODE))
from models import ctf5, watermark_pipeline as pipe
from capacity_tables import ATTACKS, compare, verify_files

SIDES = (32, 48, 64, 72, 80, 84)
LOGOS = ("cict", "ctu")
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def host_array(row):
    path = CODE / row["source_path"]
    assert sha(path.read_bytes()) == row["source_sha256"], path
    original = cv2.imread(str(path), cv2.IMREAD_COLOR)
    small = cv2.resize(original, (256, 256), interpolation=cv2.INTER_AREA)
    assert sha(small.tobytes()) == row["resized_bgr_sha256"], path
    return small


def logo_path(name):
    return CODE / "data" / "watermark" / (name + ".png")


def logo_array(name, size):
    gray = cv2.imread(str(logo_path(name)), cv2.IMREAD_GRAYSCALE)
    assert gray.shape == (64, 64)
    return cv2.resize(
        (gray > 127).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST
    )


def evaluate_case(host, image, logo, side, folder):
    cv2.setRNGSeed(42)
    np.random.seed(42)
    wm = logo_array(logo, side)
    region = pipe._roi_layout(wm.size)[1]
    plan = pipe.prepare_embedding(host, wm, N=12, seed=42, inner_ratio=0)
    info = dict(
        image=image,
        logo=logo,
        side=side,
        payload_bits=wm.size,
        roi_side=region,
        radius=118 - region // 2,
        rois=len(plan.positions),
        keypoints=len(plan.safe_kp),
        watermark_sha256=sha(wm.tobytes()),
        centers=[list(pt.pt) for pt in plan.positions],
    )
    if not plan.positions:
        return dict(**info, status="no_roi", alpha=None, trials=[], results=[])
    # optimize_alpha_ctf5 accepts a grayscale (0 or 255) image, not bits.
    alpha, best, trials = ctf5.optimize_alpha_ctf5(
        host, wm * 255, N=12, seed=42, use_affine_correction=True
    )
    assert len(trials) == 5 and all(t["roi_count"] == len(plan.positions) for t in trials)
    winner = max(trials, key=lambda t: t["J"])
    assert (winner["alpha"], winner["J"]) == (alpha, best)
    marked = plan.render(alpha)
    psnr = cv2.PSNR(host, marked)
    ssim = structural_similarity(host, marked, channel_axis=2, data_range=255)
    assert abs(psnr - winner["conditions"]["clean"]["psnr"]) < 1e-10
    basename = f"{image}_{logo}_{side}"
    if not cv2.imwrite(str(folder / f"{basename}.png"), marked):
        raise OSError(f"Cannot write {basename}.png")
    attacks = {
        "none": marked,
        "jpeg_q80": pipe.attack_jpeg(marked, 80),
        "rotate_5deg": pipe.attack_rotation(marked, 5),
        "center_crop_20pct": pipe.attack_center_cropping(marked, 20),
    }
    results, recovered = [], {}
    # Record whether the unmodified decoder had a geometric estimate.
    registration = pipe._registration_candidates
    trace = []

    def track(*args, **kwargs):
        primary, alt = registration(*args, **kwargs)
        trace.append((primary is None, alt is not None))
        return primary, alt

    pipe._registration_candidates = track
    try:
        for name, received in attacks.items():
            trace.clear()
            decoded = pipe.extract_watermark(
                received,
                plan.safe_des,
                plan.safe_kp,
                alpha,
                plan.positions,
                wm.shape,
                42,
                use_affine_correction=True,
                inner_ratio=0,
            )
            assert len(trace) == 1 and decoded.shape == wm.shape
            assert np.all((decoded == 0) | (decoded == 1))
            recovered[name] = np.packbits(decoded)
            errors = int(np.count_nonzero(wm != decoded))
            nc = float(
                (wm * decoded).sum() / (np.sqrt(float(wm.sum()) * float(decoded.sum())) + 1e-12)
            )
            results.append(
                dict(
                    attack=name,
                    errors=errors,
                    nc=nc,
                    ber=errors / wm.size,
                    direct=int(trace[0][0]),
                    alternative=int(trace[0][1]),
                    received_sha256=sha(received.tobytes()),
                    decoded_sha256=sha(decoded.tobytes()),
                )
            )
    finally:
        pipe._registration_candidates = registration
    np.savez_compressed(folder / (basename + ".npz"), target=np.packbits(wm), **recovered)
    return dict(
        **info,
        status="embedded",
        alpha=alpha,
        J=best,
        psnr=psnr,
        ssim=float(ssim),
        marked_sha256=sha(marked.tobytes()),
        trials=trials,
        results=results,
    )


def select_count(keypoints, luminance, side, safe_radius, mode):
    if safe_radius <= 0:
        return 0, 0
    scored = []
    for keypoint in keypoints:
        dx = abs(keypoint.pt[0] - 128)
        dy = abs(keypoint.pt[1] - 128)
        if mode == "circle":
            valid = 0 < np.hypot(dx, dy) < safe_radius
        elif mode == "axis_margin":
            valid = (dx < safe_radius) and (dy < safe_radius) and (dx + dy > 0)
        else:
            raise ValueError(mode)
        if not valid:
            continue
        x, y = int(round(keypoint.pt[0])), int(round(keypoint.pt[1]))
        aligned = pipe.align_roi_center_to_jpeg_grid(x, y, side // 2, 256, 256)
        if aligned is None:
            continue
        ax, ay, x0, y0, x1, y1 = aligned
        roi = luminance[y0:y1, x0:x1]
        if roi.shape != (side, side):
            continue
        scored.append((pipe.calculate_entropy(roi), ax, ay))
    scored.sort(key=lambda entry: entry[0], reverse=True)
    selected = []
    for _, x, y in scored:
        if len(selected) >= 12:
            break
        if not any(abs(x - px) < side and abs(y - py) < side for px, py in selected):
            selected.append((x, y))
    return len(scored), len(selected)


def run_host(task):
    """Test both logos on one host and compare the two placement rules."""
    row, sides = task
    host = host_array(row)
    luminance = cv2.cvtColor(host, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    points, _ = cv2.SIFT_create().detectAndCompute(luminance, None)
    cases, selections = [], []
    for side in sides:
        region = pipe._roi_layout(side * side)[1]
        radius = 118 - region / 2
        circle = select_count(points or [], luminance, region, radius, "circle")
        axis = select_count(points or [], luminance, region, radius, "axis_margin")
        selections.append(
            dict(
                image=row["image"],
                watermark_side=side,
                roi_side=region,
                safe_radius=radius,
                circle_candidates=circle[0],
                axis_margin_candidates=axis[0],
                circle_selected=circle[1],
                axis_margin_selected=axis[1],
            )
        )
        for logo in LOGOS:
            result = evaluate_case(host, row["image"], logo, side, OUT / "artifacts")
            assert result["rois"] == circle[1]
            cases.append(result)
    return cases, selections


def flatten(records):
    """Use the same case, trial and attack keys as Online Resource 2."""
    cases, trials, runs = [], [], []
    for record in records:
        case = {k: v for k, v in record.items() if k not in ("results", "trials", "centers")}
        case["centers"] = json.dumps(record["centers"])
        cases.append(case)
        for i, t in enumerate(record["trials"], 1):
            trial = dict(
                image=case["image"],
                side=case["side"],
                logo=case["logo"],
                trial=i,
                phase=t["phase"],
                alpha=t["alpha"],
                J=t["J"],
                chosen=t["alpha"] == case["alpha"],
            )
            for condition, scores in t["conditions"].items():
                trial.update({condition + "_" + k: v for k, v in scores.items()})
            trials.append(trial)
        for a in record["results"] or [dict(attack=k) for k in ATTACKS]:
            runs.append({**case, **a})
    return {"cases.csv": cases, "ctf5_trials.csv": trials, "runs.csv": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    verify_files()
    assert pipe.COEFF_POS == [(1, 1)] and ctf5.pipe is pipe
    inputs = read(CODE / "data/manifest.csv")
    hosts = {r["id"]: r for r in inputs if r["kind"] == "host"}
    rows = read(REF / "hosts.csv")
    assert len(rows) == 30 and set(hosts) == {r["image"] for r in rows}
    for row in rows:
        entry = hosts[row["image"]]
        assert row["source_sha256"] == entry["sha256"]
        row["source_path"] = entry["path"]
    for logo in LOGOS:
        entry = next(r for r in inputs if r["kind"] == "logo" and r["id"] == logo)
        assert sha(logo_path(logo).read_bytes()) == entry["sha256"]

    # A small end-to-end check covers both accepted and rejected placements.
    sides = (64,) if args.sample else SIDES
    if args.sample:
        rows = [r for r in rows if r["image"] in ("Female", "1.1.08")]
    (OUT / "artifacts").mkdir(parents=True, exist_ok=True)
    cases, selections = [], []
    with ProcessPoolExecutor(max_workers=int(os.environ["WM_WORKERS"])) as executor:
        for records, control in executor.map(run_host, [(r, sides) for r in rows]):
            cases.extend(records)
            selections.extend(control)
            print(f"Evaluated {len(cases)} host, logo and size combinations.", flush=True)

    tables = flatten(cases)
    tables["region_selection.csv"] = selections
    for name, rows_out in tables.items():
        with (OUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(dict.fromkeys(k for row in rows_out for k in row))
            )
            writer.writeheader()
            writer.writerows(rows_out)
        compare(name, args.sample)
    if args.sample:
        assert len(cases) == 4 and sum(r["rois"] > 0 for r in cases) == 2
        print("Sample matched. No full-table estimates were produced.")


if __name__ == "__main__":
    main()
