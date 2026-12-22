"""Verify all paired observations, aggregate seeds first and bootstrap by host."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs/table17"
P = RESULTS.parent / "system_pair"


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def write(x, stem):
    x.to_csv(RESULTS / (stem + ".csv"), encoding="utf-8-sig", index=False, float_format="%.12g")


def raw(mode):
    return pd.concat(
        [read(f) for f in sorted((RESULTS / mode).glob("*.csv"))], ignore_index=True
    )


pair = ["image", "watermark"]
keys = pair + ["attack", "seed"]
s = raw("main")
q = read(RESULTS / "main_quality.csv")
c = read(P / "catalog.csv")
assert len(q) == len(q.drop_duplicates(pair)) == 60
assert q.image.nunique() == 30 and q.groupby("image").watermark.nunique().eq(2).all()
assert q.groupby("image")[["left", "top", "sift_refs"]].nunique().eq(1).all().all()
assert len(s) == 17280 and len(c) == 240 and not s.duplicated(keys).any()
assert s.groupby(pair).size().eq(288).all()
assert (
    s.groupby(pair + ["attack"])
    .seed.apply(lambda v: sorted(v) in [[0], [1001, 1002, 1003, 1004, 1005]])
    .all()
)
assert len(s.merge(c, on=list(c), validate="many_to_one")) == len(s)
assert (
    s.groupby(pair + ["attack"])
    .size()
    .unstack()
    .eq(c.set_index("attack").nseeds, axis="columns")
    .all()
    .all()
)
assert (q.R_alpha == q.D_alpha).all()
assert (q.A_psnr - q.M_psnr + q.psnr_gap).abs().max() < 1e-8
assert q.sift_refs.min() > 0
# Archived runs identify the source before formatting. Fresh runs identify this copy.
original_runner = "c1507b03ab2b019104b3c71eeb0cb57ad84f3f0caba17a3791f0d2623c0f4a1d"
for mode in ("main", "pilot"):
    env = json.loads((RESULTS / (mode + "_env.json")).read_text())
    assert env["runner"] in (
        original_runner,
        hashlib.sha256((ROOT / "experiments/table17_run.py").read_bytes()).hexdigest(),
    )
pi = raw("pilot")
assert len(pi) == 60
assert len(pi.merge(s, on=list(pi), validate="one_to_one")) == len(pi)
q0 = read(P / "quality.csv").query("system=='new'")
q = q.merge(
    q0[pair + ["alpha", "psnr", "ssim", "nroi"]].rename(
        columns={f: "B_" + f for f in ["alpha", "psnr", "ssim", "nroi"]}
    ),
    on=pair,
    validate="one_to_one",
)
assert len(q) == 60 and (q.R_alpha == q.B_alpha).all()
q["eligible"] = q.psnr_gap.abs() <= 0.2
base = read(P / "measurements.csv").query("system=='new'")
s = s.merge(
    base[keys + ["errors", "nc"]].rename(columns={"errors": "B_errors", "nc": "B_nc"}),
    on=keys,
    validate="one_to_one",
)
assert len(s) == 17280
s = s.merge(q[pair + ["eligible"]], on=pair, validate="many_to_one")
assert len(s) == 17280
methods = ["R", "D", "A", "M", "B"]
metrics = []
for k in methods:
    s[k + "_ber"] = 100 * s[k + "_errors"] / 4096
    assert s[k + "_ber"].between(0, 100).all() and s[k + "_nc"].between(0, 1.0000001).all()
    metrics.extend([k + "_ber", k + "_nc"])
    if k != "B":
        metrics.append(k + "_direct")
        assert s[k + "_hash"].str.len().eq(64).all()
for _, v in q[q.A_alpha == q.R_alpha].iterrows():
    assert v.R_hash == v.A_hash
    ix = (s.image == v.image) & (s.watermark == v.watermark)
    assert (s.loc[ix, "R_hash"] == s.loc[ix, "A_hash"]).all()
core = pair + ["attack", "family", "selection", "eligible"]
df = s.groupby(core, as_index=False)[metrics].mean()
assert len(df) == 14400
write(q, "quality")
write(df, "per_pair")
write(
    df.groupby(["attack", "family", "selection"], as_index=False)[metrics].mean(), "by_attack"
)
write(
    df.groupby(["attack", "family", "watermark"], as_index=False)[metrics].mean(),
    "by_attack_logo",
)
old17 = [
    "HistogramEqualization",
    "CenterCrop_20%",
    "Median_3x3",
    "CornerCrop_25%",
    "Rotate_45deg",
]
oldhosts = ["texmos3.s512", "kodim03", "kodim15", "Female", "1.1.09"]
sub = df[df.attack.isin(old17) & df.image.isin(oldhosts)]
assert len(sub) == 50
write(sub, "original_subset")


def names(*f):
    return set(c.loc[c.family.isin(f), "attack"])


all239 = names(*set(c.family)) - names("clean")
paper = read(RESULTS.parent / "config_d_attacks/all_conditions.csv")
groups = {
    "clean": names("clean"),
    "all239": all239,
    "outside234": set(c[c.selection == 0].attack),
    "paper58": set(paper.dropna(subset=["table"]).attack),
    "old17": set(old17),
    "outside_sweep139": all239 - names("jpeg"),
    "rotation10": names("rotate"),
    "shear16": names("shear", "shear_extra"),
    "shear_combined32": names("shear_jpeg50", "shear_jpeg80", "shear_rotate5", "shear_scale09"),
    "zoom2": names("zoom"),
    "scale5": names("scale"),
    "center4": names("center"),
    "corner3": names("corner"),
    "noise12": names("gaussian_noise", "saltpepper", "speckle"),
    "jpeg100": names("jpeg"),
    "processing38": names(
        "gaussian_filter",
        "median",
        "average",
        "sharpen",
        "brightness",
        "contrast",
        "histogram",
        "gamma",
    ),
    "combined12": names("combined", "combined444"),
}
assert [len(v) for v in list(groups.values())[:5]] == [1, 239, 234, 58, 5]
groups.update(
    {
        a: {a}
        for a in old17
        + ["JPEG_Q80", "JPEG_Q50", "Rotate_1deg", "Rotate_5deg", "Rotate_30deg", "Rotate_90deg"]
    }
)
groups.update({"family_" + k: names(k) for k in sorted(set(c.family))})
write(
    pd.DataFrame(
        [(k, a) for k, v in groups.items() for a in sorted(v)], columns=["group", "attack"]
    ),
    "group_membership",
)
summary = []
paired = []
quality = []
hosts = []
ix = np.random.default_rng(20261219).integers(0, 30, (20000, 30))
for logo in ["both", "ctu", "cict"]:
    use = q if logo == "both" else q[q.watermark == logo]
    for k in methods:
        quality.append(
            dict(
                logo=logo,
                method=k,
                n=len(use),
                alpha_min=use[k + "_alpha"].min(),
                alpha_max=use[k + "_alpha"].max(),
                alpha_mean=use[k + "_alpha"].mean(),
                psnr=use[k + "_psnr"].mean(),
                ssim=use[k + "_ssim"].mean(),
            )
        )
    for group, attacks in groups.items():
        rows = df[df.attack.isin(attacks)]
        trials = s[s.attack.isin(attacks)]
        if logo != "both":
            rows = rows[rows.watermark == logo]
            trials = trials[trials.watermark == logo]
        h = rows.groupby("image")[metrics].mean()
        assert len(h) == 30 and len(rows) == len(attacks) * len(use)
        hosts.append(h.reset_index().assign(group=group, logo=logo))
        meta = dict(group=group, logo=logo, conditions=len(attacks), trials=len(trials))
        for k in methods:
            summary.append(
                dict(
                    **meta,
                    method=k,
                    ber_pct=h[k + "_ber"].mean(),
                    sd_ber=h[k + "_ber"].std(),
                    nc=h[k + "_nc"].mean(),
                    sd_nc=h[k + "_nc"].std(),
                    direct=int(trials[k + "_direct"].sum()) if k != "B" else np.nan,
                )
            )
        for a, b, protocol in [("R", "D", "same_alpha"), ("A", "M", "matched_psnr")]:
            v = (h[b + "_ber"] - h[a + "_ber"]).to_numpy()
            lo, hi = np.quantile(v[ix].mean(axis=1), [0.025, 0.975])
            paired.append(
                dict(
                    **meta,
                    protocol=protocol,
                    dwt_minus_rdwt_pp=v.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    rdwt_lower=int((v > 1e-10).sum()),
                    tied=int((np.abs(v) <= 1e-10).sum()),
                    dwt_lower=int((v < -1e-10).sum()),
                    rdwt_minus_dwt_nc=(h[a + "_nc"] - h[b + "_nc"]).mean(),
                )
            )
summary = pd.DataFrame(summary)
paired = pd.DataFrame(paired)
write(summary, "summary")
write(paired, "paired")
write(pd.DataFrame(quality), "quality_summary")
write(pd.concat(hosts, ignore_index=True), "by_host")
main = summary.query("logo=='both'").pivot(index="group", columns="method", values="ber_pct")
print(
    "PSNR matched:",
    int(q.eligible.sum()),
    "adjusted:",
    int((q.R_alpha != q.A_alpha).sum()),
    "max gap:",
    q.psnr_gap.abs().max(),
)
print(pd.DataFrame(quality).head(5).round(5).to_string(index=False))
print(main.loc[list(groups)[:23], methods].round(4))
print(
    paired.query("group=='all239' or (group=='rotation10' and logo=='both')")
    .round(4)
    .to_string(index=False)
)
print("PASS, all trials checked")
