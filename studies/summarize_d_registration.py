"""Audit and aggregate paired P, F, A and D. Run after ablate_d_registration.py."""

from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1] / "outputs"
out = root / "registration_ablation"


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def save(df, stem):
    df.to_csv(out / (stem + ".csv"), index=False, encoding="utf-8-sig")


pairs = ["image", "watermark"]
key = pairs + ["attack"]
trial = key + ["seed"]
raw = pd.concat([read(f) for f in sorted((out / "runs").glob("new_*.csv"))], ignore_index=True)
ref = read(root / "system_pair/measurements.csv").query("system=='new'")
q = read(root / "config_d_verification/quality.csv")
assert len(raw) == len(ref) == 17280 and len(q) == 60
assert raw.image.nunique() == 30 and raw.watermark.nunique() == 2
assert not raw.duplicated(trial).any()
assert len(raw.merge(q, on=pairs + ["alpha"], validate="many_to_one")) == len(raw)
r = raw.merge(ref, on=trial + ["alpha", "family", "selection", "nseeds"], validate="one_to_one")
assert (
    len(r) == len(raw)
    and (r.D_hash == r.bits_sha256).all()
    and (r.D_errors == r.errors).all()
    and (r.D_nc == r.nc).all()
)
assert (raw.A_hash == np.where(raw.auto_full == 1, raw.F_hash, raw.P_hash)).all()
assert (raw.D_hash == np.where(raw.switched == 1, raw.F_hash, raw.A_hash)).all()
assert (raw.switched == (raw.q_full > raw.q_primary)).all()
assert (raw.ambiguous == raw.q_primary.notna()).all()
assert (raw.groupby(key).size().values == raw.groupby(key).nseeds.first().values).all()
old = read(root / "affine_refinement/results.csv").query("group=='original'").copy()
old["attack"] = old.attack.str.replace("^shear_", "Shear_", regex=True)
prev = old[pairs + ["alpha"]].drop_duplicates()
audit = q[pairs + ["alpha", "marked_sha256"]].merge(
    prev, on=pairs, suffixes=("_D", "_prior"), validate="one_to_one"
)
audit["equal_alpha"] = audit.alpha_D == audit.alpha_prior
save(audit, "alpha_audit")
matched = old.merge(
    raw[raw.seed.isin([0, 1001])],
    on=key + ["alpha"],
    validate="one_to_one",
    suffixes=("_old", "_now"),
)
print("alpha shared", audit.equal_alpha.sum(), "overlap", len(matched))
for new, prior in [("A", "B"), ("D", "D")]:
    nc_prior = "B_nc" if prior == "B" else "D_nc_old"
    check = (matched[new + "_errors"] == matched[prior + "_ber"] * 4096) & (
        abs(matched[new + "_nc_now"] - matched[nc_prior]) < 1e-12
    )
    print(new, "prior matches", check.sum(), "/", len(check))
    if not check.all():
        save(matched[~check], "prior_mismatch_" + new)
modes = ["P", "F", "A", "D"]
names = ["Partial", "Full", "Adaptive", "Adaptive + QIM"]
cols = []
for k in modes:
    raw[k + "_ber"] = 100 * raw[k + "_errors"] / 4096
    cols.extend([k + "_ber", k + "_nc"])
raw["qim_delta_pp"] = raw.D_ber - raw.A_ber
raw["qim_saved_bits"] = raw.A_errors - raw.D_errors
raw["qim_gap"] = raw.q_full - raw.q_primary
save(
    raw.loc[
        raw.ambiguous == 1,
        trial
        + [
            "family",
            "matches",
            "p_ok",
            "f_ok",
            "q_primary",
            "q_full",
            "qim_gap",
            "switched",
            "qim_saved_bits",
            "qim_delta_pp",
        ]
        + cols,
    ].sort_values("qim_delta_pp"),
    "qim_cases",
)
df = raw.groupby(key + ["family", "selection", "nseeds"], as_index=False)[cols].mean()
assert len(df) == 14400 and df.groupby("attack").size().eq(60).all()
assert len(df[df.family == "clean"]) == 60
save(df, "per_pair")
save(df.groupby(["attack", "family", "watermark"], as_index=False)[cols].mean(), "per_attack")
groups = {
    "clean": ["clean"],
    "shear8": ["shear"],
    "shear_extra": ["shear_extra"],
    "shear16": ["shear", "shear_extra"],
    "compound32": ["shear_rotate5", "shear_scale09", "shear_jpeg50", "shear_jpeg80"],
    "rotations": ["rotate"],
    "scaling": ["scale"],
    "JPEG": ["jpeg"],
    "center": ["center"],
    "corner": ["corner"],
}
for f in groups["compound32"]:
    groups[f] = [f]
printed = read(root / "config_d_attacks/all_conditions.csv").dropna(subset=["table"])
assert printed.attack.nunique() == 58
for mark in ["ctu", "cict"]:
    compare = df[df.watermark == mark].groupby("attack")[["D_ber", "D_nc"]].mean()
    refstats = printed[printed.watermark == mark].set_index("attack")
    assert np.allclose(
        compare.loc[refstats.index].values,
        refstats[["ber_pct_mean", "nc_mean"]].values,
        rtol=0,
        atol=1e-12,
    )


def subset(t, g):
    if g == "paper58":
        return t[t.attack.isin(printed.attack)]
    if g == "table14":
        # The frozen archive labels the geometry subset as 11.
        return t[t.attack.isin(printed[printed.table == 11].attack)]
    if g == "all239":
        return t[t.family != "clean"]
    if g == "outside234":
        return t[t.selection == 0]
    if g == "other191":
        return t[~t.family.str.startswith("shear") & (t.family != "clean")]
    if g == "all_shear48":
        return t[t.family.str.startswith("shear")]
    if g == "geometry31":
        return t[t.family.isin(groups["shear16"] + ["rotate", "scale"])]
    return t[t.family.isin(groups[g])]


rng = np.random.default_rng(20261219)
idx = rng.integers(0, 30, (20000, 30))
results = []
stats = []
counts = []
byhost = []
for g in [
    "all239",
    "outside234",
    "other191",
    "all_shear48",
    "geometry31",
    "paper58",
    "table14",
    *groups,
]:
    t = subset(df, g)
    for logo in ["both", "ctu", "cict"]:
        p = t if logo == "both" else t[t.watermark == logo]
        z = subset(raw, g)
        if logo != "both":
            z = z[z.watermark == logo]
        meta = dict(
            group=g,
            logo=logo,
            conditions=p.attack.nunique(),
            n_pairs_conditions=len(p),
            n_inputs=len(z),
        )
        assert len(p) == meta["conditions"] * (60 if logo == "both" else 30)
        for m, n in zip(modes, names):
            results.append(
                dict(**meta, method=n, ber_pct=p[m + "_ber"].mean(), nc=p[m + "_nc"].mean())
            )
        c = z[z.ambiguous == 1]
        counts.append(
            dict(
                **meta,
                full_auto=int(z.auto_full.sum()),
                qim_compared=len(c),
                qim_switched=int(c.switched.sum()),
                improved=int((c.qim_delta_pp < 0).sum()),
                worse=int((c.qim_delta_pp > 0).sum()),
                equal=int((c.qim_delta_pp == 0).sum()),
                hosts_switched=c[c.switched == 1].image.nunique(),
                ber_A_compared=c.A_ber.mean(),
                ber_D_compared=c.D_ber.mean(),
                saved_bits_raw=int(c.qim_saved_bits.sum()),
            )
        )
        h = p.groupby("image", sort=True)[cols].mean()
        assert len(h) == 30
        byhost.append(h.reset_index().assign(group=g, logo=logo))
        for m, b in [("A", "P"), ("A", "F"), ("D", "A"), ("D", "P"), ("D", "F")]:
            d = (h[m + "_ber"] - h[b + "_ber"]).to_numpy()
            lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
            stats.append(
                dict(
                    **meta,
                    contrast=m + " minus " + b,
                    delta_ber_pp=d.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    delta_nc=(h[m + "_nc"] - h[b + "_nc"]).mean(),
                    hosts_better=sum(d < 0),
                    hosts_worse=sum(d > 0),
                    hosts_equal=sum(d == 0),
                )
            )
s = pd.DataFrame(results)
save(s, "summary")
save(pd.DataFrame(stats), "paired")
save(pd.DataFrame(counts), "decision_counts")
save(pd.concat(byhost), "by_host")
table = ["shear16", "compound32", "other191", "all239"]
report = (
    s[s.logo == "both"]
    .pivot(index="method", columns="group", values="ber_pct")
    .loc[names, table]
)
print(report.to_string())
print(pd.DataFrame(counts).query("group=='all239'").to_string(index=False))
print(
    pd.DataFrame(stats)
    .query("logo=='both' and group in @table and contrast=='D minus A'")
    .to_string(index=False)
)
