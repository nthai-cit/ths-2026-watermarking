from pathlib import Path
import pandas as pd
import numpy as np

h = Path(__file__).resolve().parent
a = pd.read_csv(h / "scores.csv")
ids = ["group", "image", "roi", "logo"]
assert len(a) == 2008 and not a.duplicated(ids + ["scope"]).any()
assert a[["lpips", "dists"]].notna().all().all()
assert (
    a.groupby(["group", "image", "roi", "scope"])[["x", "y", "width", "height"]]
    .nunique()
    .eq(1)
    .all()
    .all()
)
pairs = pd.read_csv(h / "pairs.csv")
r = pd.read_csv(h / "regions.csv")
assert a.query('scope=="full"').shape[0] == 118 and len(r) == 135
b = a[a.roi != 0].merge(r, on=["group", "image", "roi"], validate="m:1")
assert (
    (b.x >= b.rx).all()
    and (b.y >= b.ry).all()
    and (b.x + b.width <= b.rx + 184).all()
    and (b.y + b.height <= b.ry + 184).all()
)
coverage_rows = a.query('scope=="maxcoverage64"')
c = a.query('scope=="contrast64"')
match = coverage_rows.merge(c, on=ids, validate="1:1")
assert ((abs(match.x_x - match.x_y) >= 64) | (abs(match.y_x - match.y_y) >= 64)).all()
assert (match.fraction_x >= match.fraction_y).all()
flags = coverage_rows[ids + ["fraction"]].rename(columns={"fraction": "coverage"})
metrics = ["lpips", "dists"]
allsub = [a]
for cut in (0.25, 0.5, 0.75, 0.9, 1):
    filtered = (
        a[a.scope.isin(["maxcoverage64", "contrast64"])]
        .merge(flags, on=ids)
        .query("coverage>=@cut")
        .copy()
    )
    filtered.scope = filtered.scope + "_" + str(int(cut * 100))
    allsub.append(filtered.drop(columns="coverage"))
a = pd.concat(allsub, ignore_index=True)


def save(x, name):
    x.to_csv(h / (name + ".csv"), index=False, float_format="%.10g")


q = (
    a.groupby(["group", "image", "logo", "scope"])[metrics + ["fraction", "sd"]]
    .mean()
    .reset_index()
)
q["regions"] = a.groupby(["group", "image", "logo", "scope"]).size().to_numpy()
assert q.groupby(["group", "image", "scope"]).size().eq(2).all()
both = (
    q.groupby(["group", "image", "scope"])[metrics + ["fraction", "sd", "regions"]]
    .mean()
    .reset_index()
)
both["logo"] = "both"
q = pd.concat([q, both], ignore_index=True)
save(q, "hosts")
out = []
diff = []
for (g, logo_id, k), v in q.groupby(["group", "logo", "scope"]):
    row = dict(
        group=g,
        logo=logo_id,
        scope=k,
        hosts=len(v),
        regions=int(v.regions.sum()) if k != "full" else None,
        coverage=v.fraction.mean(),
        local_sd=v.sd.mean(),
    )
    for m in metrics:
        row.update(
            {
                m + "_mean": v[m].mean(),
                m + "_sd": v[m].std(),
                m + "_median": v[m].median(),
                m + "_max": v[m].max(),
                m + "_worst": v.loc[v[m].idxmax(), "image"],
            }
        )
    out.append(row)
    other = k.replace("maxcoverage64", "contrast64").replace("low", "high")
    if other == k:
        continue
    baseline = q.query("group==@g and logo==@logo_id and scope==@other")
    delta = v.set_index("image")[metrics] - baseline.set_index("image")[metrics]
    assert len(delta) == len(v) and not delta.isna().any().any()
    indices = np.random.default_rng(20261224).integers(0, len(v), (20000, len(v)))
    for m in metrics:
        x = delta[m].to_numpy()
        lo, hi = (
            np.percentile(x[indices].mean(axis=1), [2.5, 97.5])
            if len(v) > 1
            else (np.nan, np.nan)
        )
        diff.append(
            dict(
                group=g,
                logo=logo_id,
                scope=k,
                reference=other,
                metric=m,
                hosts=len(v),
                delta=x.mean(),
                lower=int((x < 0).sum()),
                higher=int((x > 0).sum()),
                lower95=lo,
                upper95=hi,
            )
        )
s = pd.DataFrame(out)
d = pd.DataFrame(diff)
save(s, "summary")
save(d, "contrasts")
print(
    s.query(
        'logo=="both" and scope in ["full","roi184","maxcoverage64_50","contrast64_50","low64","high64"]'
    )
    .round(5)[
        [
            "group",
            "scope",
            "hosts",
            "regions",
            "coverage",
            "lpips_mean",
            "lpips_sd",
            "dists_mean",
            "dists_sd",
        ]
    ]
    .to_string(index=False)
)
print(
    s.query(
        'group=="main" and logo!="both" and scope in ["full","roi184","maxcoverage64_50","contrast64_50"]'
    )
    .round(6)[["logo", "scope", "lpips_mean", "lpips_sd", "dists_mean", "dists_sd"]]
    .to_string(index=False)
)
print(
    d.query(
        'logo=="both" and (scope=="maxcoverage64_50" or (group=="main" and scope in ["low64","low128","maxcoverage64_25","maxcoverage64_75"]))'
    )
    .round(6)
    .to_string(index=False)
)
print("coverage by roi", r.groupby("group").low_pixels.agg(["size", "sum", "min", "max"]))
print("no intersect", r.query("low_pixels==0").groupby("group").size())
