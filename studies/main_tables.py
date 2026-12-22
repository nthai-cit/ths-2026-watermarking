"""Reconstruct quality, recovery and attack summaries for Section 4.4."""

import pandas as pd
from study_inputs import ROOT, OUT, np, os, json

dest = ROOT / "outputs/config_d_attacks"
supp = ROOT / "new_paper/supplementary"
src = ROOT / "outputs/fresh_main" if os.environ.get("WM_MODE") == "run" else OUT
keys = ["image", "watermark"]


def read(f):
    return pd.read_csv(f, float_precision="round_trip")


def emit(df, name):
    df.to_csv(dest / (name + ".csv"), index=False)


def require_equal(data, target, by, cols):
    a = data.set_index(by).sort_index()
    b = target.set_index(by).sort_index()
    assert a.index.is_unique and a.index.equals(b.index)
    differences = []
    for col in cols:
        keep = (
            np.isclose(a[col], b[col], atol=1e-12, rtol=0)
            if pd.api.types.is_numeric_dtype(a[col])
            else a[col].eq(b[col]).to_numpy()
        )
        if not keep.all():
            differences.append(
                pd.DataFrame(
                    {"field": col, "actual": a.loc[~keep, col], "expected": b.loc[~keep, col]}
                ).reset_index()
            )
    if differences:
        emit(pd.concat(differences, ignore_index=True), "differences")
        raise ValueError("The regenerated records differ. See differences.csv.")


quality = read(src / "quality.csv")
raw = pd.concat([read(f) for f in sorted((src / "runs").glob("*.csv"))], ignore_index=True)
assert len(quality) == 60 and len(raw) == 17280
if src != OUT:
    require_equal(
        quality,
        read(OUT / "quality.csv"),
        keys,
        ["alpha", "nroi", "J", "psnr", "ssim", "marked_sha256"],
    )
    expected = pd.concat([read(f) for f in sorted((OUT / "runs").glob("*.csv"))])
    require_equal(
        raw, expected, keys + ["attack", "seed"], ["errors", "bits_sha256", "nc", "ber"]
    )
    for path in (src / "trials").glob("*.json"):
        assert json.loads(path.read_text()) == json.loads(
            (OUT / "trials" / path.name).read_text()
        )
assert not raw.duplicated(keys + ["attack", "seed"]).any()
raw["ber_pct"] = 100 * raw.errors / 4096
clean = raw[raw.attack == "Original_No_Attack"]
data = quality.merge(clean[keys + ["errors", "nc", "ber_pct"]], on=keys, validate="1:1")
emit(data, "table9")
emit(
    data.groupby("watermark")[["alpha", "psnr", "ssim"]]
    .agg(["mean", "std", "min", "max"])
    .reset_index(),
    "table6",
)
emit(
    data.groupby("watermark")
    .agg(
        nc=("nc", "mean"),
        sd_nc=("nc", "std"),
        ber_pct=("ber_pct", "mean"),
        sd_ber=("ber_pct", "std"),
        exact=("errors", lambda x: int((x == 0).sum())),
    )
    .reset_index(),
    "table8",
)
s7 = read(supp / "Table_S7.csv")
# Only the immutable base archive uses the original attack group numbers.
archive_to_print = {8: 11, 9: 12, 10: 13, 11: 14}
if set(s7.main_table.dropna()) != set(archive_to_print):
    raise ValueError("Unexpected table labels in the archived attack catalogue.")
s7["main_table"] = s7.main_table.map(archive_to_print).astype("Int64")
attacked = raw[raw.attack != "Original_No_Attack"]
g = (
    attacked.groupby(keys + ["attack"])
    .agg(seeds=("seed", "size"), nc=("nc", "mean"), ber_pct=("ber_pct", "mean"))
    .reset_index()
)
assert len(g) == 14340
require_equal(g, read(supp / "Table_S9.csv"), keys + ["attack"], ["seeds", "nc", "ber_pct"])
s9 = g.copy()
s9.insert(0, "table", s9.attack.map(s7.set_index("attack").main_table))
emit(s9, "Table_S9")
summary = (
    g.groupby(["attack", "watermark"])
    .agg(
        nc_mean=("nc", "mean"),
        nc_sd=("nc", "std"),
        ber_pct_mean=("ber_pct", "mean"),
        ber_pct_sd=("ber_pct", "std"),
    )
    .reset_index()
)
summary = s7[["attack", "main_table"]].merge(summary, on="attack", validate="1:m")
emit(summary, "all_by_logo")
for n in archive_to_print.values():
    emit(summary[summary.main_table == n], f"table{n}")

# Average logo outcomes within each host before computing across-host dispersion.
hosts = g.groupby(["image", "attack"])[["nc", "ber_pct"]].mean().reset_index()
emit(
    hosts.groupby("attack")[["nc", "ber_pct"]].agg(["mean", "std", "min", "max"]).reset_index(),
    "Table_S22",
)
sets = {
    "all": s7,
    "outside_selection": s7[s7.in_search == 0],
    "different_single_operations": s7[s7.other_single == 1],
}
for group in [
    "average",
    "gaussian_filter",
    "median",
    "sharpen",
    "gaussian_noise",
    "speckle",
    "brightness",
    "contrast",
    "gamma",
    "histogram",
    "jpeg2000",
    "scale",
    "zoom",
    "shear_16",
]:
    sets[group] = s7[s7.family == group]
rows = []
for group, selected in sets.items():
    per_host = (
        hosts[hosts.attack.isin(selected.attack)].groupby("image")[["nc", "ber_pct"]].mean()
    )
    assert len(per_host) == 30
    rows.append(
        dict(
            group=group,
            conditions=len(selected),
            hosts=30,
            NC=per_host.nc.mean(),
            NC_sd=per_host.nc.std(),
            BER_pct=per_host.ber_pct.mean(),
            BER_sd_pp=per_host.ber_pct.std(),
        )
    )
emit(pd.DataFrame(rows), "Table_S8")
color = set(read(supp / "hosts.csv").query("color==1").image)
assert len(color) == 15
scores = hosts[hosts.image.isin(color)].groupby("attack")[["nc", "ber_pct"]].mean()
rows = []
for q in (80, 50):
    for op, original in (
        ("none", None),
        ("rotate5", "Rotate_5deg"),
        ("resize09", "Scale_0.9"),
        ("center20", "CenterCrop_20%"),
    ):
        for sampling in (420, 444):
            jpeg = f"JPEG_Q{q}" if sampling == 420 else f"jpeg{q}_444"
            attack = (
                jpeg if not original else f"{op}_jpeg{q}" + ("_444" if sampling == 444 else "")
            )
            rows.append(
                dict(
                    attack=attack,
                    q=q,
                    op=op,
                    sampling=sampling,
                    n_hosts=len(color),
                    **scores.loc[attack].to_dict(),
                    geometry_only_BER_pct=scores.loc[original, "ber_pct"] if original else None,
                    jpeg_only_BER_pct=scores.loc[jpeg, "ber_pct"],
                )
            )
emit(pd.DataFrame(rows), "Table_S10")
print("Verified 17,280 observations and reconstructed 14,340 seed-averaged rows.")
