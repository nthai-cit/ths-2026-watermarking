"""Rebuild Table 5a and check denominators, selection and all four conditions."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference/Table_5a"
OUT = ROOT / "outputs/capacity"
SIDES = (32, 48, 64, 72, 80, 84)
ATTACKS = ("none", "jpeg_q80", "rotate_5deg", "center_crop_20pct")
PAIR = ["image", "logo", "side"]
KEYS = {
    "cases.csv": PAIR,
    "runs.csv": PAIR + ["attack"],
    "ctf5_trials.csv": PAIR + ["trial"],
    "region_selection.csv": ["image", "watermark_side"],
    "summary.csv": ["side", "logo", "attack"],
}


def verify_files():
    hashes = json.loads((REF / "SHA256.json").read_text())
    assert set(hashes) == set(KEYS) | {"hosts.csv"}
    for file, expected in hashes.items():
        if hashlib.sha256((REF / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected Table 5a reference file: {file}")


def load(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"image": str})


def compare(name, sample=False):
    """Compare generated records to the matching rows in Online Resource 2."""
    actual, expected = load(OUT / name), load(REF / name)
    if sample:
        side = "watermark_side" if name == "region_selection.csv" else "side"
        expected = expected[expected.image.isin(["Female", "1.1.08"]) & (expected[side] == 64)]
    keys = KEYS[name]
    for frame in (actual, expected):
        assert not frame.duplicated(keys).any()
    pd.testing.assert_frame_equal(
        actual.set_index(keys).sort_index(),
        expected.set_index(keys).sort_index(),
        check_like=True,
        check_dtype=False,
        rtol=0,
        atol=1e-12,
    )
    print(f"Matched {len(actual)} rows of {name}.")


def validate(source):
    cases = load(source / "cases.csv")
    trials = load(source / "ctf5_trials.csv")
    runs = load(source / "runs.csv")
    control = load(source / "region_selection.csv")
    hosts = sorted(load(REF / "hosts.csv").image)
    design = pd.MultiIndex.from_product([hosts, ["cict", "ctu"], SIDES], names=PAIR)
    assert len(hosts) == len(set(hosts)) == 30
    assert cases.set_index(PAIR).sort_index().index.equals(design)
    assert (cases.payload_bits == cases.side**2).all()
    assert (cases.radius == 118 - cases.roi_side / 2).all()
    assert cases.groupby(["image", "side"]).centers.nunique().eq(1).all()
    assert len(control) == 180
    matched = cases.merge(
        control, left_on=["image", "side"], right_on=["image", "watermark_side"], validate="m:1"
    )
    assert len(matched) == 360 and matched.rois.eq(matched.circle_selected).all()
    assert matched.keypoints.eq(matched.circle_candidates).all()
    valid = cases[cases.rois > 0].set_index(PAIR).sort_index()
    missing = cases[cases.rois == 0]
    assert len(valid) == 266 and valid.status.eq("embedded").all()
    assert len(missing) == 94 and missing.status.eq("no_roi").all()
    assert missing[["alpha", "J", "psnr", "ssim"]].isna().all().all()

    # Compare all five candidates, using the first maximum to break ties.
    grouped = trials.sort_values("trial", kind="stable").groupby(PAIR)
    assert grouped.size().eq(5).all() and grouped.alpha.nunique().eq(5).all()
    assert grouped.chosen.sum().eq(1).all()
    winners = trials.loc[grouped.J.idxmax()].set_index(PAIR).sort_index()
    assert winners.index.equals(valid.index) and winners.chosen.all()
    np.testing.assert_allclose(
        winners[["alpha", "J"]], valid[["alpha", "J"]], rtol=0, atol=1e-12
    )
    assert set(runs.attack) == set(ATTACKS) and len(runs) == 1440
    assert not runs.duplicated(PAIR + ["attack"]).any()
    assert runs.set_index(PAIR).index.unique().sort_values().equals(design)
    for name in ATTACKS:
        block = runs[runs.attack == name].set_index(PAIR).sort_index()
        pd.testing.assert_frame_equal(
            block[cases.set_index(PAIR).columns],
            cases.set_index(PAIR).sort_index(),
            check_dtype=False,
        )
        assert block.loc[block.rois == 0, ["errors", "nc", "ber"]].isna().all().all()
        accepted = block.loc[valid.index]
        assert accepted.nc.between(0, 1).all() and accepted.ber.between(0, 1).all()
        np.testing.assert_allclose(
            accepted.errors / accepted.payload_bits, accepted.ber, rtol=0, atol=1e-12
        )
    return runs, control


def aggregate(runs):
    """Count hosts once, and weight all eligible host and logo pairs equally."""
    for side in SIDES:
        for attack in ATTACKS:
            subset = runs[(runs.side == side) & (runs.attack == attack)]
            for logo in ("cict", "ctu", "both"):
                data = subset if logo == "both" else subset[subset.logo == logo]
                valid = data[data.rois > 0]
                yield dict(
                    side=side,
                    logo=logo,
                    attack=attack,
                    roi_side=data.roi_side.iloc[0],
                    radius=data.radius.iloc[0],
                    cases=len(data),
                    embedded=len(valid),
                    hosts_with_roi=valid.image.nunique(),
                    mean_rois=data.rois.mean(),
                    direct=int(valid.direct.sum()),
                    alpha120=int(valid.alpha.eq(120).sum()),
                    alpha=valid.alpha.mean(),
                    psnr=valid.psnr.mean(),
                    ssim=valid.ssim.mean(),
                    nc=valid.nc.mean(),
                    ber=valid.ber.mean(),
                    median_ber=valid.ber.median(),
                )


def main():
    verify_files()
    OUT.mkdir(exist_ok=True, parents=True)
    source = OUT if os.environ["WM_MODE"] == "run" else REF
    runs, control = validate(source)
    summary = pd.DataFrame(aggregate(runs))
    summary.to_csv(OUT / "summary.csv", index=False)
    compare("summary.csv")
    control.to_csv(OUT / "selection.csv", index=False)
    paper = summary[(summary.logo == "both") & (summary.attack == "none")].copy()
    paper["ber_pct"] = 100 * paper.ber
    paper = paper[
        [
            "side",
            "roi_side",
            "radius",
            "hosts_with_roi",
            "mean_rois",
            "alpha",
            "psnr",
            "ssim",
            "nc",
            "ber_pct",
        ]
    ]
    precision = dict(mean_rois=2, alpha=2, psnr=2, ssim=4, nc=4, ber_pct=2)
    for key, digits in precision.items():
        paper[key] = paper[key].map(lambda v: f"{v:.{digits}f}" if pd.notna(v) else "")
    paper.to_csv(OUT / "table5a.csv", index=False)
    print(paper.to_string(index=False))


if __name__ == "__main__":
    main()
