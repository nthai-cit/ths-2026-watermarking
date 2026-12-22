"""Validate and summarize Table 33. Use 'pilot' for a test, no arguments for the full results."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import sys
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs"
RESULTS = BASE / "table19"
TEST = "pilot" in sys.argv
SRC = RESULTS / ("pilot" if TEST else "main")
DEST = RESULTS / "pilot_analysis" if TEST else RESULTS
DEST.mkdir(exist_ok=True)


def save(name, x):
    x.to_csv(DEST / (name + ".csv"), index=False, float_format="%.12g")


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


Q = read(RESULTS / ("pilot_quality.csv" if TEST else "prepare_quality.csv"))
KEY = ["image", "watermark", "arm", "mode"]
Q["job"] = Q[KEY].agg("_".join, axis=1)
Q["abs_gap"] = Q.gap.abs()
Q["reused"] = (Q["mode"] == "fixed").astype(int)
REF = {"A": "A", "B": "A", "C": "D2", "D2": "D2", "E": "D2"}
SN = np.array([1366, 1365, 682, 683])
BANDS = {
    "A": {"HL": [0, 2], "LH": [1, 3]},
    "B": {"HL": [0], "LH": [1], "HH": [2, 3]},
    "C": {"HL": [0, 1, 2, 3]},
}
BANDS.update(D2=BANDS["A"], E=BANDS["B"])
SLOTS = {"kept": [0, 1], "moved": [2, 3], "from_HL": [2], "from_LH": [3], "all": [0, 1, 2, 3]}
STAGES = ["float", "rounded", "color"]
OLD = [
    "HistogramEqualization",
    "Rotate_90deg",
    "CornerCrop_25%",
    "Contrast_1.4",
    "Brightness_+60",
]
PILOT = ["Original_No_Attack", *OLD, "JPEG_Q80", "SaltPepper_0.05", "Shear_x_0.1_scale09"]
HOSTS = ["texmos3.s512", "kodim17", "Lena", "kodim03", "Female"]
cat = read(BASE / "system_pair/catalog.csv")
if TEST:
    cat = cat[cat.attack.isin(PILOT)]
assert cat.attack.nunique() == len(cat) == (9 if TEST else 240)
expected = [
    (a, s)
    for a, n in zip(cat.attack, cat.nseeds)
    for s in (range(1001, 1006) if n == 5 else [0])
]
assert len(expected) == (13 if TEST else 288)
gm = read(BASE / "table17/group_membership.csv")
gm = gm[~gm.group.isin(["old17"]) & gm.attack.isin(cat.attack)]
groups = {g: list(x.attack) for g, x in gm.groupby("group")}
groups["legacy5"] = OLD
if not TEST:
    assert len(groups["all239"]) == 239 and set(groups["all239"]) == set(cat.attack) - {
        "Original_No_Attack"
    }
    assert set(groups["outside234"]) == set(cat[cat.selection == 0].attack)
    assert set(groups["outside_sweep139"]) == set(groups["all239"]) - set(groups["jpeg100"])
    assert len(groups["paper58"]) == 58
save(
    "group_membership",
    pd.DataFrame([(g, a) for g, v in groups.items() for a in v], columns=["group", "attack"]),
)
assert Q.job.is_unique and len(Q) == (42 if TEST else 417)
assert (
    Q.groupby(["image", "watermark", "side"])[
        ["ref_desc", "origins", "sift_refs", "nroi", "ref_psnr", "ref_alpha"]
    ]
    .nunique()
    .max()
    .max()
    == 1
)
assert (Q.eligible == (Q.abs_gap <= 0.2)).all()
assert Q.groupby(KEY[:3]).matched.sum().eq(1).all()
assert Q[Q["mode"] == "fixed"].groupby(KEY[:2]).arm.nunique().eq(5).all()
assert Q[Q["mode"] == "fixed"].alpha.eq(Q[Q["mode"] == "fixed"].ref_alpha).all()
save("unmatched", Q[(Q.matched == 1) & (Q.eligible == 0)])


def check_pilot(f, df, cols):
    if not TEST and (RESULTS / "pilot" / f.name).exists():
        short = read(RESULTS / "pilot" / f.name)
        view = df[df.attack.isin(short.attack)].reset_index(drop=True)
        pd.testing.assert_frame_equal(short[cols], view[cols], check_exact=True)
        return len(view)
    return 0


def one(q):
    folder = RESULTS / "reverse" if q.mode == "reverse" else SRC
    file = folder / (q.job + ".csv")
    t = read(file)
    assert (t[KEY].agg("_".join, axis=1) == q.job).all()
    assert list(zip(t.attack, t.seed)) == expected
    assert t.errors.between(0, 4096).all() and t.nc.between(0, 1.00000001).all()
    assert t.choice.isin(["direct", "primary", "alternate"]).all()
    pilot = check_pilot(file, t, t.columns)
    f = folder / (q.job + ".drift.csv")
    d = read(f)
    check_pilot(f, d, d.columns)
    assert list(zip(d.attack, d.seed, d["rank"])) == [
        (a, s, i) for a, s in [(a, -1) for a in STAGES] + expected for i in range(q.nroi)
    ]
    z = d.iloc[:, 3:].to_numpy().reshape(len(t) + 3, q.nroi, 8)
    assert np.isfinite(z).all() and np.min(z) >= 0 and (z[:, :, 4:] <= SN).all()
    if q.nroi == 1:
        np.testing.assert_array_equal(z[3:, 0, 4:].sum(axis=1), t.errors)
    z = z.mean(axis=1)
    stats = {}
    for band, ix in {**BANDS[q.arm], **SLOTS}.items():
        total = SN[ix].sum()
        stats["drift_" + band] = z[:, ix].sum(axis=1) / total
        stats["raw_" + band] = stats["drift_" + band] * q.alpha
        stats["err_" + band] = 100 * z[:, np.array(ix) + 4].sum(axis=1) / total
    a = t[["attack", "nc"]].copy()
    a["ber"] = t.errors * 100 / 4096
    for name in ["direct", "primary", "alternate"]:
        a[name] = (t.choice == name).astype(float)
    a["two"] = t.two
    a = pd.concat([pd.DataFrame(dict(attack=STAGES)), a], ignore_index=True)
    a = pd.concat([a, pd.DataFrame(stats)], axis=1)
    a["job"] = q.job
    return a, pilot, len(d)


def protocols():
    fixed = Q[Q["mode"] == "fixed"]
    near = Q[Q.matched == 1]
    valid = near[near.eligible == 1]
    common = valid[valid.groupby(["image", "watermark", "side"]).arm.transform("size") == 3]
    assert common.side.eq(256).all()
    out = dict(
        fixed=fixed, matched=valid, common256=common, nearest=near[near.arm.isin(["C", "D2"])]
    )
    if not TEST:
        rev = read(RESULTS / "reverse_quality.csv")
        rev["job"] = rev[KEY].agg("_".join, axis=1)
        rev["abs_gap"] = rev.gap.abs()
        rev["reused"] = (rev["mode"] == "fixed").astype(int)
        c = fixed[fixed.arm == "C"].copy()
        c["ref_psnr"] = c.psnr
        c["gap"] = c["abs_gap"] = 0
        c["eligible"] = c["matched"] = 1
        assert len(rev) == 60 and rev.abs_gap.max() <= 0.2
        assert rev.job.isin(fixed.job).sum() == 58
        assert rev[rev.reused == 1].marked.isin(fixed.marked).all()
        assert np.array_equal(
            rev.set_index(KEY[:2]).ref_psnr.sort_index(), c.set_index(KEY[:2]).psnr.sort_index()
        )
        out["reverse"] = pd.concat([c, rev], ignore_index=True)
    return out


QUAL = ["alpha", "psnr", "ssim", "nroi", "abs_gap", "gap", "reused"]


def summarize(data):
    # Every included host has both logos. Groups already averaged over seeds and conditions.
    frames = []
    for protocol, q in protocols().items():
        assert q.groupby(["arm", "image"]).size().eq(2).all()
        x = q[["job", "image", "watermark", "arm", *QUAL]].merge(
            data, on="job", how="inner", validate="one_to_many"
        )
        x = x.drop(columns=["job"])
        for logo, df in [
            ("both", x),
            ("cict", x[x.watermark == "cict"]),
            ("ctu", x[x.watermark == "ctu"]),
        ]:
            g = df.groupby(["arm", "group"])
            r = g.mean(numeric_only=True)
            r["pairs"] = g.size()
            r["hosts"] = r.pairs // (2 if logo == "both" else 1)
            r["max_gap"] = g.abs_gap.max()
            r["min_alpha"] = g.alpha.min()
            r["max_alpha"] = g.alpha.max()
            r = r.reset_index()
            r.insert(0, "logo", logo)
            r.insert(0, "protocol", protocol)
            frames.append(r)
    return pd.concat(frames, ignore_index=True)


@lru_cache(None)
def weights(n):
    draws = np.random.default_rng(20261219).integers(n, size=(20000, n))
    return np.array([np.bincount(d, minlength=n) for d in draws], dtype=float) / n


def paired(df):
    # Pair first, then average watermark types within each host before resampling.
    metrics = [
        "ber",
        "nc",
        "psnr",
        "ssim",
        "drift_moved",
        "err_moved",
        "drift_kept",
        "err_kept",
        "drift_all",
        "err_all",
    ]
    idx = ["image", "watermark", "group"]
    effects = []
    hosts = []
    for protocol, q in protocols().items():
        x = q[["job", "image", "watermark", "arm", *QUAL]].merge(
            df, on="job", validate="one_to_many"
        )
        for arm, base in [("B", "A"), ("E", "D2"), ("C", "D2")]:
            if arm not in set(x.arm):
                continue
            left = x[x.arm == arm].set_index(idx)[metrics].sort_index()
            right = x[x.arm == base].set_index(idx).loc[left.index, metrics]
            diff = left - right
            contrast = arm + "-" + base
            for logo in ("both", "ctu", "cict"):

                def filter_logo(d):
                    return (
                        (d if logo == "both" else d.xs(logo, level="watermark"))
                        .groupby(["image", "group"])
                        .mean()
                    )

                delta = filter_logo(diff)
                pivot = delta.unstack().dropna(axis=1, how="all")
                assert pivot.notna().all().all()
                low, high = np.quantile(
                    weights(len(pivot)) @ pivot.values, [0.025, 0.975], axis=0
                )
                a, b = filter_logo(left), filter_logo(right)

                def means(d):
                    return d.unstack().loc[:, pivot.columns].mean().values

                e = pivot.columns.to_frame(index=False)
                e.columns = ["metric", "group"]
                e = e.assign(
                    protocol=protocol,
                    contrast=contrast,
                    logo=logo,
                    hosts=len(pivot),
                    variant=means(a),
                    reference=means(b),
                    delta=pivot.mean().values,
                    lo=low,
                    hi=high,
                    lower=(pivot < -1e-12).sum().values,
                    higher=(pivot > 1e-12).sum().values,
                    equal=(pivot.abs() <= 1e-12).sum().values,
                    loo_min=((pivot.sum() - pivot.max()) / (len(pivot) - 1)).values,
                    loo_max=((pivot.sum() - pivot.min()) / (len(pivot) - 1)).values,
                )
                effects.append(e)
                hosts.append(
                    delta.reset_index().assign(protocol=protocol, contrast=contrast, logo=logo)
                )
    save("host_deltas", pd.concat(hosts, ignore_index=True))
    return pd.concat(effects, ignore_index=True)


def rdwt_quality():
    rows = []
    for size, folder in [(184, "table17_184"), (368, "table17")]:
        d = read(BASE / folder / "quality.csv")
        assert len(d) == 60 and d.eligible.all() and d.groupby("image").size().eq(2).all()
        assert d.R_alpha.eq(d.D_alpha).all()
        for label, u, v in [("fixed", "R", "D"), ("matched", "A", "M")]:
            for metric in ["psnr", "ssim", "alpha"]:
                a, b = d[u + "_" + metric], d[v + "_" + metric]
                delta = (a - b).groupby(d.image).mean()
                lo, hi = np.quantile(weights(30) @ delta.to_numpy(), [0.025, 0.975])
                rows.append(
                    dict(
                        roi=size,
                        logo_size=size // 184 * 32,
                        protocol=label,
                        metric=metric,
                        rdwt=a.mean(),
                        dwt=b.mean(),
                        rdwt_minus_dwt=delta.mean(),
                        lo=lo,
                        hi=hi,
                        min_pair=(a - b).min(),
                        max_pair=(a - b).max(),
                        rdwt_higher_pairs=int((a > b).sum()),
                    )
                )
    save("table17_embedding", pd.DataFrame(rows))


def main():
    rdwt_quality()
    trials = []
    pcount = 0
    dcount = 0
    jobs = Q
    if not TEST:
        rev = protocols()["reverse"]
        jobs = pd.concat([Q, rev[rev["mode"] == "reverse"]], ignore_index=True)
    for q in jobs.itertuples():
        t, p, d = one(q)
        trials.append(t)
        pcount += p
        dcount += d
    if not TEST:
        assert pcount == 42 * 13
    t = pd.concat(trials, ignore_index=True)
    cond = t.groupby(["job", "attack"], as_index=False).mean(numeric_only=True)
    assert len(cond) == len(jobs) * (len(cat) + 3)
    for name in STAGES:
        groups[name] = [name]
    blocks = []
    for g, attacks in groups.items():
        y = cond[cond.attack.isin(attacks)]
        assert len(y) == len(jobs) * len(attacks)
        blocks.append(y.groupby("job", as_index=False).mean(numeric_only=True).assign(group=g))
    df = pd.concat(blocks, ignore_index=True)
    save("per_job", df)
    full = summarize(df)
    full["conditions"] = full.group.map({g: len(v) for g, v in groups.items()})
    save("summary", full)
    effects = paired(df)
    save("paired", effects)
    by = summarize(cond[~cond.attack.isin(STAGES)].rename(columns={"attack": "group"}))
    save("by_attack", by.rename(columns={"group": "attack"}))
    cond.to_csv(DEST / "per_condition.csv.gz", index=False, float_format="%.12g")
    old = cond[cond.attack.isin(OLD)]
    subset = []
    for protocol, q in protocols().items():
        q = q[q.image.isin(HOSTS)]
        subset.append(
            q[KEY + ["job", "alpha", "psnr", "ssim", "nroi", "gap", "eligible"]]
            .merge(old, on="job")
            .assign(protocol=protocol)
        )
    save("original_subset", pd.concat(subset, ignore_index=True))
    quality = full[full.group == "clean"][
        [
            "protocol",
            "arm",
            "logo",
            "pairs",
            "hosts",
            *QUAL,
            "max_gap",
            "min_alpha",
            "max_alpha",
            "ber",
            "nc",
        ]
    ]
    save("quality_summary", quality)
    bands = []
    for r in full.to_dict("records"):
        for b, ix in {**BANDS[r["arm"]], **SLOTS}.items():
            bands.append(
                {
                    **{
                        k: r[k]
                        for k in ["protocol", "arm", "logo", "pairs", "group", "conditions"]
                    },
                    "band_or_slots": b,
                    "bits_per_roi": SN[ix].sum(),
                    "mean_abs_over_alpha": r["drift_" + b],
                    "mean_abs": r["raw_" + b],
                    "pre_vote_ber_pct": r["err_" + b],
                }
            )
    save("drift", pd.DataFrame(bands))
    save(
        "registration_counts",
        t[~t.attack.isin(STAGES)]
        .groupby("job", as_index=False)[["primary", "direct", "alternate", "two"]]
        .sum(),
    )
    results = dict(
        jobs=len(jobs),
        original_jobs=len(Q),
        decodes=len(jobs) * len(expected),
        conditions=len(cat) - 1,
        pilot_exact=pcount,
        reference_exact=len(Q[Q.arm == "A"]) * len(expected),
        drift_records=dcount,
        attack_decodes=len(jobs) * (len(expected) - 1),
        bootstrap_seed=20261219,
        resamples=20000,
        pandas=pd.__version__,
        numpy=np.__version__,
    )
    (DEST / "verification.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    main()
