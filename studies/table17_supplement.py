"""Regenerate Tables S3 and S4 for the paired wavelet ablation from the saved trials."""

from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs/table17"
PROTOCOLS = {"matched_psnr": ("A", "M"), "same_alpha": ("R", "D")}
GROUPS = [
    "clean",
    "rotation10",
    "shear16",
    "shear_combined32",
    "zoom2",
    "scale5",
    "noise12",
    "processing38",
    "center4",
    "corner3",
    "combined12",
    "jpeg100",
    "family_jpeg444",
    "family_jpeg2000",
    "paper58",
    "outside_sweep139",
    "all239",
    "outside234",
    "HistogramEqualization",
    "CenterCrop_20%",
    "Median_3x3",
    "CornerCrop_25%",
    "Rotate_45deg",
    "JPEG_Q80",
    "JPEG_Q50",
]


def build():
    details, summaries = [], []
    rng = np.random.default_rng(20261219)
    draws = rng.integers(0, 30, (20000, 30))
    for side, folder in [(184, "table17_184"), (368, "table17")]:
        root = ROOT / "outputs" / folder

        def read(name):
            return pd.read_csv(root / (name + ".csv"), float_precision="round_trip")

        members = read("group_membership")
        groups = {g: set(r.attack) for g, r in members.groupby("group")}
        core = [groups[k] for k in GROUPS[1:14]]
        assert sum(map(len, core)) == 239 and set.union(*core) == groups["all239"]
        assert len(groups["paper58"]) == 58
        q = read("main_quality")
        pairs = ["image", "watermark"]
        assert len(q) == 60 and q.image.nunique() == 30 and not q.duplicated(pairs).any()
        assert q.groupby("image")[["left", "top", "sift_refs"]].nunique().eq(1).all().all()
        assert (q.R_alpha == q.D_alpha).all() and (q.M_psnr - q.A_psnr).abs().max() <= 0.2
        paired = read("paired").set_index(["group", "logo", "protocol"])
        means = read("summary").set_index(["group", "logo", "method"])
        raw = pd.concat(
            [
                pd.read_csv(f, float_precision="round_trip")
                for f in sorted((root / "main").glob("*.csv"))
            ]
        )
        assert len(raw) == 17280 and not raw.duplicated(pairs + ["attack", "seed"]).any()
        assert raw.groupby(pairs).size().eq(288).all()
        assert (
            raw.groupby(pairs + ["attack"])
            .seed.apply(lambda a: sorted(a) in ([0], [1001, 1002, 1003, 1004, 1005]))
            .all()
        )
        key = pairs + ["attack", "family", "nseeds", "selection"]
        cols = [k + "_" + f for k in "RDAM" for f in ("errors", "nc")]
        data = (
            raw.groupby(key, as_index=False)[cols]
            .mean()
            .merge(q, on=pairs, validate="many_to_one")
        )
        assert len(data) == 14400 and data.groupby(pairs).attack.nunique().eq(240).all()
        size = 32 if side == 184 else 64
        for protocol, methods in PROTOCOLS.items():
            d = data[key + ["left", "top", "sift_refs"]].copy()
            d.insert(0, "protocol", protocol)
            d.insert(0, "logo_side", size)
            d.insert(0, "roi_side", side)
            d["paper58"] = d.attack.isin(groups["paper58"]).astype(int)
            for name, code in zip(("RDWT", "DWT"), methods):
                for field in ("alpha", "psnr", "ssim", "nc"):
                    d[name + "_" + field] = data[code + "_" + field]
                d[name + "_ber_pct"] = data[code + "_errors"] * (100 / size**2)
            details.append(d)
            for group in GROUPS:
                t = d[d.attack.isin(groups[group])]
                assert len(t) == 60 * len(groups[group])
                for logo in ("both", "ctu", "cict"):
                    subset = t if logo == "both" else t[t.watermark == logo]
                    h = subset.groupby("image").mean(numeric_only=True)
                    assert len(h) == 30
                    delta = h.DWT_ber_pct - h.RDWT_ber_pct
                    lo, hi = np.quantile(delta.to_numpy()[draws].mean(axis=1), [0.025, 0.975])
                    ref = paired.loc[group, logo, protocol]
                    np.testing.assert_allclose(
                        [delta.mean(), lo, hi],
                        [ref.dwt_minus_rdwt_pp, ref.ci_low, ref.ci_high],
                        atol=1e-8,
                        rtol=0,
                    )
                    assert int((delta > 1e-10).sum()) == ref.rdwt_lower
                    assert int((delta < -1e-10).sum()) == ref.dwt_lower
                    row = dict(
                        roi_side=side,
                        logo_side=size,
                        protocol=protocol,
                        logo=logo,
                        group=group,
                        conditions=len(groups[group]),
                        trials=int(subset.nseeds.sum()),
                        hosts=30,
                    )
                    for name, code in zip(("RDWT", "DWT"), methods):
                        for field in ("psnr", "ssim", "nc", "ber_pct"):
                            k = name + "_" + field
                            row[k] = h[k].mean()
                            if field in ("nc", "ber_pct"):
                                assert (
                                    abs(row[k] - means.loc[(group, logo, code), field]) < 1e-8
                                )
                    row.update(
                        delta_pp=delta.mean(),
                        ci_low=lo,
                        ci_high=hi,
                        rdwt_lower=int(ref.rdwt_lower),
                        tied=int(ref.tied),
                        dwt_lower=int(ref.dwt_lower),
                    )
                    summaries.append(row)
    for n, frame in [(3, pd.DataFrame(summaries)), (4, pd.concat(details, ignore_index=True))]:
        frame.to_csv(
            DEST / f"Table_S{n}.csv", encoding="utf-8-sig", index=False, float_format="%.12g"
        )
        print("Table", n, len(frame))


if __name__ == "__main__":
    build()
