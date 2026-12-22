"""Aggregate within seed, then condition. Pair inference at host level."""

from pathlib import Path
import pandas as pd
import numpy as np
import sys

RESULTS = Path(__file__).resolve().parents[1] / "outputs" / "table18"


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def write(d, name):
    d.to_csv(RESULTS / (name + ".csv"), encoding="utf-8-sig", index=False)


def runs(mode):
    return pd.concat(
        [read(p) for p in sorted((RESULTS / mode).glob("*.csv"))], ignore_index=True
    )


pairs = ["image", "watermark"]
trial = pairs + ["attack", "seed"]
key = pairs + ["attack", "family", "selection", "nseeds"]


def check(t):
    assert not t.duplicated(trial).any()
    assert t.groupby(pairs).size().eq(288).all()
    assert (
        t.groupby(pairs + ["attack"])
        .seed.apply(lambda s: sorted(s.tolist()) in [[0], [1001, 1002, 1003, 1004, 1005]])
        .all()
    )
    assert t.groupby(key).size().eq(t.groupby(key).nseeds.first()).all()
    assert t.attack.nunique() == 240


r = runs("main")
q = read(RESULTS / "main_quality.csv")
preview = "preview" in sys.argv
assert len(r) == len(q) * 288 == 17280
check(r)
assert len(q) == len(q.drop_duplicates(pairs)) == 60 and q.image.nunique() == 30
old = read(RESULTS.parent / "system_pair/measurements.csv").query("system=='new'")
z = r.merge(old, on=trial + ["alpha", "family", "nseeds", "selection"], validate="one_to_one")
assert (
    len(z) == len(r)
    and (z.S_hash == z.bits_sha256).all()
    and (z.S_nc == z.nc).all()
    and (z.S_errors == z.errors).all()
)
pilot = runs("pilot")
assert len(pilot) == 60
t = pilot.merge(r, on=trial, validate="one_to_one")
for k in "SONM":
    assert (t[k + "_hash_x"] == t[k + "_hash_y"]).all()
assert (r[r.S_choice == "identity"].S_hash == r[r.S_choice == "identity"].N_hash).all()
assert (r[r.M_choice == "identity"].M_hash == r[r.M_choice == "identity"].N_hash).all()
r = r.merge(q, on=pairs + ["alpha"], validate="many_to_one")
assert len(r) == 17280
if not preview:
    mt = runs("matched")
    mq = read(RESULTS / "matched_quality.csv")
    check(mt)
    assert len(mt) == 24 * 288 and len(mq) == 24
    assert (mq.S_n == mq.O_n).all()
    a = q.merge(mq, on=pairs, validate="one_to_one")
    assert len(a) == 24 and (a.S_n_y == a[["S_n_x", "O_n_x"]].min(axis=1)).all()
    for k in "SO":
        same = a[a[k + "_n_x"] == a[k + "_n_y"]]
        assert (same[k + "_marked_x"] == same[k + "_marked_y"]).all()
        new = mt[trial + [k + "_hash", k + "_nc", k + "_errors"]].rename(
            columns={k + "_" + c: k + "c_" + c for c in ["hash", "nc", "errors"]}
        )
        r = r.merge(new, on=trial, how="left", validate="one_to_one")
        missing = r[k + "c_hash"].isna()
        assert (missing == (r.S_n == r.O_n)).all()
        for c in ("hash", "nc", "errors"):
            r.loc[missing, k + "c_" + c] = r.loc[missing, k + "_" + c]
        nochange = r[k + "_n"] <= r["O_n" if k == "S" else "S_n"]
        assert (r.loc[nochange, k + "_hash"] == r.loc[nochange, k + "c_hash"]).all()
    quality = pd.concat([mq, q[q.S_n == q.O_n]], ignore_index=True)
    assert len(quality) == 60 and (quality.S_n == quality.O_n).all()
    write(quality, "equal_count_quality")
methods = ["S", "O", "N", "M"] + ([] if preview else ["Sc", "Oc"])
scores = []
for k in methods:
    r[k + "_ber"] = r[k + "_errors"] * 100 / 4096
    scores.extend([k + "_ber", k + "_nc"])
    assert r[k + "_ber"].between(0, 100).all() and r[k + "_nc"].between(0, 1 + 1e-10).all()
feat = []
for k in "SOM":
    b = k + "_"
    assert (r[b + "inliers"] <= r[b + "matches"]).all() and (
        r[b + "repeated"] <= r[b + "visible"]
    ).all()
    r[b + "fallback"] = (r[b + "choice"] == "identity").astype(int)
    r[b + "match_pct"] = 100 * r[b + "matches"] / r["S_refs" if k == "S" else "O_refs"]
    r[b + "repeat_pct"] = 100 * r[b + "repeated"] / r[b + "visible"].replace(0, np.nan)
    r[b + "inlier_pct"] = (
        100 * r[b + "inliers"] / r[b + "matches"].where(r[b + "choice"] != "identity")
    )
    feat.extend(
        b + c
        for c in [
            "kp",
            "visible",
            "repeated",
            "matches",
            "inliers",
            "fallback",
            "match_pct",
            "repeat_pct",
            "inlier_pct",
        ]
    )
df = r.groupby(key, as_index=False)[scores + feat].mean()
assert len(df) == 14400
paper = read(RESULTS.parent / "config_d_attacks/all_conditions.csv")
prior = ["Rotate_1deg", "Rotate_5deg", "Rotate_30deg", "CenterCrop_20%", "JPEG_Q80"]
families = {
    "rotation10": ["rotate"],
    "shear16": ["shear", "shear_extra"],
    "shear_combined32": ["shear_jpeg50", "shear_jpeg80", "shear_rotate5", "shear_scale09"],
    "other_processing": [
        "gaussian_filter",
        "median",
        "average",
        "sharpen",
        "brightness",
        "contrast",
        "histogram",
        "gamma",
    ],
    "noise12": ["speckle", "gaussian_noise", "saltpepper"],
    "JPEG100": ["jpeg"],
    "scale5": ["scale"],
    "zoom2": ["zoom"],
    "center4": ["center"],
    "corner3": ["corner"],
    "combined12": ["combined", "combined444"],
    "clean": ["clean"],
}


def groups():
    allset = set(df.attack.unique()) - {"Original_No_Attack"}
    yield "all239", allset
    yield "outside234", set(df[df.selection == 0].attack)
    yield "paper58", set(paper.dropna(subset=["table"]).attack)
    # The frozen archive labels the geometry subset as 11.
    yield "table14", set(paper[paper.table == 11].attack)
    yield "old18", set(prior)
    for n, f in families.items():
        yield n, set(df[df.family.isin(f)].attack)
    for n in prior + ["Rotate_90deg", "JPEG_Q50", "Median_3x3", "Zoom_90", "Zoom_110"]:
        yield n, {n}
    for f in sorted(df.family.unique()):
        yield "family_" + f, set(df[df.family == f].attack)


agg = []
qualityrows = []
pairdiff = []
detail = []
hostrows = []
idx = np.random.default_rng(20261219).integers(0, 30, (20000, 30))
for kind, qq in [("native", q)] + ([] if preview else [("equal_count", quality)]):
    for wm in ["both", "ctu", "cict"]:
        sub = qq if wm == "both" else qq[qq.watermark == wm]
        for k in "SO":
            qualityrows.append(
                dict(
                    design=kind,
                    watermark=wm,
                    method=k,
                    n=len(sub),
                    regions=sub[k + "_n"].mean(),
                    refs=sub[k + "_refs"].mean(),
                    psnr=sub[k + "_psnr"].mean(),
                    ssim=sub[k + "_ssim"].mean(),
                )
            )
for name, attacks in groups():
    core = df[df.attack.isin(attacks)]
    trials = r[r.attack.isin(attacks)]
    assert len(core) == len(attacks) * 60
    for logo in ["both", "ctu", "cict"]:
        sub = core if logo == "both" else core[core.watermark == logo]
        real = trials if logo == "both" else trials[trials.watermark == logo]
        host = sub.groupby("image")[scores].mean()
        assert len(host) == 30
        hostrows.append(host.reset_index().assign(group=name, logo=logo))
        meta = dict(group=name, logo=logo, conditions=len(attacks), trials=len(real))
        for k in methods:
            agg.append(
                dict(
                    **meta,
                    method=k,
                    ber_pct=host[k + "_ber"].mean(),
                    sd_ber_pct=host[k + "_ber"].std(),
                    nc=host[k + "_nc"].mean(),
                    sd_nc=host[k + "_nc"].std(),
                )
            )
        for k in "SOM":
            detail.append(
                dict(
                    **meta,
                    method=k,
                    fallback_count=int(real[k + "_fallback"].sum()),
                    no_visible=int(real[k + "_visible"].eq(0).sum()),
                    accepted_match_pct=sub[k + "_match_pct"].mean(),
                    repeat_pct=sub[k + "_repeat_pct"].mean(),
                    inliers_mean=sub[k + "_inliers"].mean(),
                    inlier_pct_when_aligned=sub[k + "_inlier_pct"].mean(),
                )
            )
        contrasts = [("O", "S"), ("N", "S"), ("M", "S"), ("O", "M")] + (
            [] if preview else [("Oc", "Sc")]
        )
        for k, b in contrasts:
            d = (host[k + "_ber"] - host[b + "_ber"]).to_numpy()
            low, high = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
            pairdiff.append(
                dict(
                    **meta,
                    contrast=k + " minus " + b,
                    ber_diff_pp=d.mean(),
                    ci_low=low,
                    ci_high=high,
                    nc_diff=(host[k + "_nc"] - host[b + "_nc"]).mean(),
                    S_or_second_lower=int((d > 1e-10).sum()),
                    same=int((abs(d) <= 1e-10).sum()),
                    first_lower=int((d < -1e-10).sum()),
                )
            )
tot = pd.DataFrame(agg)
print(
    tot.query("logo=='both' and not group.str.startswith('family_')", engine="python")
    .pivot(index="group", columns="method", values="ber_pct")
    .round(4)
    .to_string()
)
print(pd.DataFrame(qualityrows).query("watermark=='both'").to_string(index=False))
if not preview:
    write(tot, "summary")
    write(pd.DataFrame(qualityrows), "quality_summary")
    write(pd.DataFrame(pairdiff), "paired")
    write(pd.DataFrame(detail), "registration")
    write(pd.concat(hostrows), "by_host")
    write(df, "per_pair")
    write(
        df.groupby(["attack", "family", "selection", "watermark"], as_index=False)[
            scores + feat
        ].mean(),
        "by_attack_logo",
    )
    write(
        df.groupby(["attack", "family", "selection"], as_index=False)[scores + feat].mean(),
        "by_attack",
    )
    write(
        r.groupby(["attack", "family", "watermark"], as_index=False)[
            [k + "_fallback" for k in "SOM"]
        ].sum(),
        "fallback_counts",
    )
    write(
        df[
            df.image.isin(["2.1.12", "1.1.09", "motion01.512", "Female", "1.1.08"])
            & df.attack.isin(prior)
        ],
        "old_table18_subset",
    )
