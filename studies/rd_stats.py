"""Statistical units are hosts. Replicates are averaged before conditions and logos."""

import os

for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
import json
from scipy.stats import binomtest, spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs" / "review_d_batch"
S = D / "summary"
P = D / "plots"
S.mkdir(exist_ok=True)
P.mkdir(exist_ok=True)


def save(df, fn):
    df.to_csv(S / (fn + ".csv"), index=False, float_format="%.10g", encoding="utf-8-sig")


def jread(p):
    return json.loads(p.read_text(encoding="utf8"))


def plot(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(P / (name + "." + ext), dpi=175, bbox_inches="tight")
    plt.close(fig)


def paired(x):
    x = np.asarray(x, dtype=float)
    assert x.ndim == 1 and len(x) > 0 and np.isfinite(x).all()
    b = np.random.default_rng(20261224).choice(x, (20000, len(x))).mean(axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    n = int((x < -1e-10).sum())
    p = int((x > 1e-10).sum())
    return dict(
        hosts=len(x),
        delta=x.mean(),
        lo=lo,
        hi=hi,
        lower=n,
        ties=len(x) - n - p,
        higher=p,
        p_sign=binomtest(n, n + p).pvalue if n + p else 1.0,
    )


def holm(x):
    vals = np.asarray(x)
    order = vals.argsort()
    a = np.minimum(1.0, np.maximum.accumulate(vals[order] * np.arange(len(vals), 0, -1)))
    return a[order.argsort()]


def summary(df, groups, fields):
    assert not df.empty
    a = df.groupby(groups + ["image"])[fields].mean()
    s = a.groupby(level=list(range(len(groups)))).agg(["mean", "std"])
    s.columns = ["_".join(k) for k in s.columns]
    s.insert(0, "hosts", a.groupby(level=list(range(len(groups)))).size())
    return s.reset_index()


colors = ["#124c76", "#009079", "#bd501b", "#705095", "#967014"]
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "font.size": 10,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "axes.labelcolor": "#18354e",
        "text.color": "#172d3a",
    }
)


def geometry():
    g = pd.concat(
        [pd.read_csv(f) for f in sorted((D / "geometry/pairs").glob("*.csv"))],
        ignore_index=True,
    )
    assert (
        len(g) == 7800 and not g.duplicated(["image", "watermark", "attack", "threshold"]).any()
    )
    assert g.groupby(["image", "watermark", "attack"])["matches"].nunique().max() == 1
    s2 = pd.read_csv(ROOT / "new_paper/supplementary/Table_S2.csv")
    m = g[g.threshold == 3].merge(
        s2, on=["image", "watermark", "attack"], validate="one_to_many"
    )
    assert len(m) == 1560
    for a, b in [
        ("errors", "SIFT_errors"),
        ("inliers", "SIFT_inliers"),
        ("choice", "SIFT_choice"),
        ("matches", "SIFT_matches"),
    ]:
        assert (m[a] == m[b]).all(), a
    g["identity_pct"] = 100 * (g.choice == "identity")
    g["full_pct"] = 100 * (g.choice == "full")
    g["qim_pct"] = 100 * g.qim
    fields = ["ber", "nc", "matches", "inliers", "identity_pct", "full_pct", "qim_pct"]
    save(g, "geometry_all")
    save(summary(g, ["family", "threshold"], fields), "geometry_summary")
    save(summary(g, ["family", "threshold", "attack"], fields), "geometry_by_attack")
    pairs = []
    for group, d in g.groupby("family"):
        for name, t in [("all", d), *list(d.groupby("attack"))]:
            pivot = t.pivot(
                index=["image", "watermark", "attack"], columns="threshold", values="ber"
            )
            hh = t.pivot(
                index=["image", "watermark", "attack"], columns="threshold", values="hash"
            )
            for k in [1, 5, 8, 10]:
                diff = pivot[3] - pivot[k]
                pairs.append(
                    dict(
                        family=group,
                        attack=name,
                        ref=3,
                        other=k,
                        trials=len(diff),
                        bitstreams_changed=int((hh[3] != hh[k]).sum()),
                        **paired(diff.groupby(level="image").mean()),
                    )
                )
    u = pd.DataFrame(pairs)
    u["holm_family"] = u.groupby(["family", u.attack == "all"]).p_sign.transform(holm)
    save(u, "geometry_paired")
    print(u[u.attack == "all"].round(5).to_string(index=False))
    fg, axs = plt.subplots(
        1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [1.8, 1]}, layout="constrained"
    )
    rot = g[g.family == "rotate"].copy()
    rot["angle"] = rot.attack.str.extract(r"(\d+\.?\d*)")[0].astype(float)
    s = rot.groupby(["angle", "threshold"]).ber.mean().unstack()
    for i, k in enumerate(s):
        axs[0].plot(
            range(len(s)),
            s[k],
            color=colors[i],
            marker="os^DX"[i],
            label=f"{k} px",
            lw=1.5,
            ms=4,
            ls="-" if i <= 1 else "--",
        )
    axs[0].set_xticks(range(len(s)), [f"{v:g}°" for v in s.index])
    axs[0].set_ylabel("Mean BER (%)")
    axs[0].legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    axs[0].set_xlabel("Rotation angle")
    for i, grp in enumerate(["rotate", "shear"]):
        a = g[g.family == grp].groupby("threshold").ber.mean()
        axs[1].plot(
            a.index, a.values, marker="os"[i], color=colors[i], label=["Rotation", "Shear"][i]
        )
    axs[1].set_xticks(a.index)
    axs[1].set_xlabel("RANSAC threshold (pixel)")
    axs[1].legend()
    for ax in axs:
        ax.grid(axis="y", alpha=0.28)
    plot(fg, "ransac_threshold")


def texture():
    t = [jread(f) for f in sorted((D / "texture/pairs").glob("*.json"))]
    a = pd.DataFrame([v["info"] for v in t])
    b = pd.DataFrame([r for v in t for r in v["results"]])
    keys = ["group", "image", "watermark"]
    assert len(a) == 124 and len(b) == 118 * 13
    assert not a.duplicated(keys).any() and not b.duplicated(keys + ["attack"]).any()
    assert (a.status == "no_roi").sum() == 6
    b = b.merge(a, on=keys, validate="many_to_one")
    b["identity_pct"] = 100 * (b.choice == "identity")
    save(a, "texture_inputs")
    save(b, "texture_all")
    fields = ["ber", "nc", "matches", "inliers", "identity_pct"]
    save(summary(b, ["group", "attack"], fields), "texture_by_attack")
    save(summary(b, ["group", "family"], fields), "texture_by_family")
    save(summary(b, ["group", "family", "status"], fields), "texture_by_status")
    by = a.groupby(["group", "image", "status"])[
        ["points", "density", "nroi", "entropy", "local_sd", "psnr", "ssim"]
    ].mean()
    for metric in fields:
        f = b.groupby(["group", "image", "status", "family"])[metric].mean().unstack()
        by = by.join(f.add_prefix(metric + "_"))
    by = by.reset_index()
    save(by, "texture_by_host")
    smooth = by[by.group == "smoothed"].set_index("image")
    external = by[by.group == "external"].set_index("image").loc[smooth.index]
    hist = []
    for metric in [
        "points",
        "density",
        "local_sd",
        "nroi",
        "psnr",
        "ssim",
        "ber_rotate",
        "nc_rotate",
        "identity_pct_rotate",
        "ber_center",
        "ber_clean",
        "ber_jpeg",
    ]:
        hist.append(
            dict(
                metric=metric,
                original=external[metric].mean(),
                smoothed=smooth[metric].mean(),
                **paired(smooth[metric] - external[metric]),
            )
        )
    print(pd.DataFrame(hist).round(4).to_string(index=False))
    save(pd.DataFrame(hist), "texture_paired")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.75), layout="constrained")
    data = []
    for group, lab, m, c in [
        ("main", "30 primary images", "o", colors[0]),
        ("external", "19 external images", "s", colors[1]),
        ("smoothed", "10 smoothed images", "^", colors[2]),
    ]:
        tmp = by[by.group.eq(group) & by.ber_rotate.notna()]
        ax[0].scatter(
            tmp.density, tmp.ber_rotate, label=lab, s=31, marker=m, color=c, alpha=0.82
        )
        for k in ["density", "local_sd", "entropy"]:
            v = spearmanr(tmp[k], tmp.ber_rotate)
            data.append(dict(group=group, hosts=len(tmp), feature=k, spearman=v.statistic))
    save(pd.DataFrame(data), "texture_associations")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("SIFT points per 100,000 eligible pixels")
    ax[0].set_ylabel("BER over ten rotation angles (%)")
    ax[0].legend(fontsize=8)
    y = range(10)
    order = (smooth.ber_rotate - external.ber_rotate).sort_values().index
    ax[1].hlines(
        y, external.loc[order, "ber_rotate"], smooth.loc[order, "ber_rotate"], color="#afbac8"
    )
    for tmp, m, c, lab in [
        (external, "s", colors[1], "Original"),
        (smooth, "^", colors[2], "Smoothed"),
    ]:
        ax[1].scatter(tmp.loc[order, "ber_rotate"], y, color=c, marker=m, label=lab, s=26)
    ax[1].legend(loc="lower right", fontsize=8)
    ax[1].set_yticks(y, order, fontsize=8)
    ax[1].set_xlabel("BER over ten rotation angles (%)")
    for a0 in ax:
        a0.grid(axis="x", alpha=0.21)
    plot(fig, "texture")


if __name__ == "__main__":
    import sys

    {"geometry": geometry, "texture": texture}[sys.argv[1]]()

# Shared dependencies imported explicitly by the study workers.
__all__ = ["json", "np", "os", "pd", "plt"]
