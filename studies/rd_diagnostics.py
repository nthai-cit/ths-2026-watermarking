"""Secondary descriptive checks on class imbalance, copies, and matching the number of ROIs."""

from rd_ablation_stats import (
    ROOT,
    S,
    groupings,
    json,
    np,
    paired,
    path,
    pd,
    save,
    source,
    summary,
    sys,
)
import cv2


def get(name):
    return pd.read_csv(S / (name + ".csv"))


def balance():
    q = get("quality_pairs")
    info = []
    for r in q[q.method == "D"].itertuples():
        base = path / "D" / (r.image + "_" + r.watermark)
        tab = pd.read_csv(str(base) + ".csv")
        shape = (len(tab), 4096)
        logo = (
            cv2.imread(
                str(ROOT / "code_wtm01/code_wtm01/data/watermark" / (r.watermark + ".png")), 0
            )
            > 127
        ).ravel()
        with np.load(str(base) + ".npz") as b:
            for tag in ["soft", "hard"]:
                y = np.unpackbits(b[tag], axis=1).astype(bool)
                assert y.shape == shape
                fn = (~y[:, logo]).mean(axis=1) * 100
                fp = y[:, ~logo].mean(axis=1) * 100
                ber = fn * logo.mean() + fp * (1 - logo.mean())
                assert np.allclose(
                    ber, tab["errors" if tag == "soft" else "hard_errors"] * (100 / 4096)
                )
                a = (
                    pd.DataFrame(
                        dict(
                            attack=tab.attack,
                            ber=ber,
                            err_1=fn,
                            err_0=fp,
                            balanced=(fp + fn) / 2,
                            nc=tab["nc" if tag == "soft" else "hard_nc"],
                        )
                    )
                    .groupby("attack")
                    .mean()
                )
                for group, tags in groupings.items():
                    m = a.loc[sorted(tags)].mean()
                    info.append(
                        dict(
                            image=r.image,
                            watermark=r.watermark,
                            copies=r.nroi,
                            group=group,
                            vote=tag,
                            **m.to_dict(),
                        )
                    )
    df = pd.DataFrame(info)
    save(df, "vote_balance_pairs")
    results = []
    for copies in [0, 1, 2, 3]:
        hosts = df if copies == 0 else df[df.copies == copies]
        for group, g in hosts.groupby("group"):
            h = g.groupby(["image", "vote"]).mean(numeric_only=True).unstack()
            for metric in ["ber", "nc", "err_1", "err_0", "balanced"]:
                a = h[metric]
                results.append(
                    dict(
                        copies=copies,
                        group=group,
                        metric=metric,
                        soft=a.soft.mean(),
                        hard=a.hard.mean(),
                        **paired(a.soft - a.hard),
                    )
                )
    out = pd.DataFrame(results)
    save(out, "vote_balance")
    v = get("vote_paired")
    m = out[out.metric == "ber"].merge(v, on=["copies", "group"], validate="one_to_one")
    assert np.allclose(m.soft_x, m.soft_y) and np.allclose(m.hard_x, m.hard_y)
    print(
        out[(out.group == "all239") & out.copies.isin([2, 3])]
        .iloc[:, :10]
        .round(4)
        .to_string(index=False)
    )


def layout():
    q = get("quality_pairs")
    q["configuration"] = q.method.str.replace(r"Rand[0-9]+", "Random", regex=True)
    q["set"] = q.coords.map(lambda c: json.dumps(sorted(json.loads(c))))
    b = q[q.watermark == "cict"].copy()
    b["equal_count"] = b.nroi.eq(b.nbase)
    layouts = (
        b.groupby(["configuration", "image"])
        .agg(
            seeds=("nroi", "size"),
            orders=("coords", "nunique"),
            sets=("set", "nunique"),
            min_k=("nroi", "min"),
            max_k=("nroi", "max"),
            mean_k=("nroi", "mean"),
            d_k=("nbase", "mean"),
            match_k=("equal_count", "sum"),
            match_order=("same_positions", "sum"),
        )
        .reset_index()
    )
    save(layouts, "layout_hosts")
    save(
        b.groupby(["configuration", "nbase", "nroi"]).size().reset_index(name="host_seeds"),
        "layout_counts",
    )
    z = q.merge(
        get("recovery_pairs"), on=["method", "image", "watermark"], validate="one_to_many"
    )
    rows = []
    stats = []
    for method in ["Var", "Random"]:
        for k in [0, 1, 2, 3]:
            sub = z[(z.nroi == z.nbase) & (z.configuration.isin(["D", method]))]
            if k:
                sub = sub[sub.nbase == k]
            w = (
                sub.groupby(["configuration", "image", "group"])[["ber", "nc", "psnr", "ssim"]]
                .mean()
                .unstack(0)
            )
            if ("ber", method) not in w:
                continue
            w = w.dropna()
            for group, u in w.groupby(level="group"):
                for metric in ["ber", "nc", "psnr", "ssim"]:
                    a = u[metric]
                    stats.append(
                        dict(
                            first="D",
                            second=method,
                            copies=k,
                            group=group,
                            metric=metric,
                            D=a.D.mean(),
                            alternative=a[method].mean(),
                            **paired(a.D - a[method]),
                        )
                    )
                    if group == "all239":
                        for _, r in a.iterrows():
                            rows.append(
                                dict(
                                    image=_[0],
                                    alternative=method,
                                    copies=k,
                                    metric=metric,
                                    D=r.D,
                                    other=r[method],
                                )
                            )
    save(pd.DataFrame(rows), "layout_matched_hosts")
    save(pd.DataFrame(stats), "layout_matched")
    print(
        pd.DataFrame(stats)
        .query("group=='all239' and copies==0 and metric in ('ber','psnr')")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    if "layouts" not in sys.argv:
        balance()
    if "vote" not in sys.argv:
        layout()

# Shared dependencies imported explicitly by the study workers.
__all__ = ["paired", "pd", "save", "source", "summary"]
