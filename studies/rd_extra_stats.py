"""External follow-up and sensitivity to extreme host-specific observations."""

from rd_stats import D, S, pd, save, summary

d = pd.concat(
    [pd.read_csv(f) for f in sorted((D / "presence/external").glob("*.csv"))], ignore_index=True
)
assert len(d) == 38 * 1003 and d.image.nunique() == 19
assert ((d.errors <= 409) == d.accepted).all()
t = pd.read_csv(S / "texture_all.csv")
t = t[t.group.eq("external")]
matched = t[t.family.eq("clean")].merge(
    d[d.category.eq("clean")], on=["image", "watermark", "hash"], validate="one_to_one"
)
assert len(matched) == 38
save(d, "presence_external")
info = []
for name, x in d.groupby("category"):
    info.append(
        dict(
            category=name,
            n=len(x),
            accepted=x.accepted.sum(),
            mean_ber=x.ber.mean(),
            min_ber=x.ber.min(),
            max_ber=x.ber.max(),
            mean_nc=x.nc.mean(),
            min_nc=x.nc.min(),
            max_nc=x.nc.max(),
            hosts_any=x.groupby("image").accepted.max().sum(),
        )
    )
s = pd.DataFrame(info)
save(s, "presence_external_summary")
print(s.round(4).to_string(index=False))
t["accepted_pct"] = t.errors.le(409) * 100
save(summary(t, ["family"], ["accepted_pct"]), "presence_external_positives")
# For each 3-vs-k contrast, recompute mean without each host in turn.
g = pd.read_csv(S / "geometry_all.csv")
rows = []
for fam, x in g.groupby("family"):
    x = x.groupby(["image", "threshold"]).ber.mean().unstack()
    for k in [1, 5, 8, 10]:
        delta = x[3] - x[k]
        for key in x.index:
            rows.append(
                dict(
                    family=fam,
                    other=k,
                    host=key,
                    individual=delta.loc[key],
                    with_all=delta.mean(),
                    without_this=delta.drop(key).mean(),
                )
            )
save(pd.DataFrame(rows), "geometry_influence")
x = pd.read_csv(S / "texture_by_host.csv")
y = x[x.group == "smoothed"].set_index("image")
z = x[x.group == "external"].set_index("image").loc[y.index]
f = pd.DataFrame(index=y.index)
for col in [
    "points",
    "density",
    "nroi",
    "local_sd",
    "ber_clean",
    "ber_rotate",
    "nc_rotate",
    "identity_pct_rotate",
    "ber_center",
    "ber_jpeg",
    "psnr",
    "ssim",
]:
    f[col + "_original"] = z[col]
    f[col + "_smooth"] = y[col]
    f["delta_" + col] = y[col] - z[col]
save(f.reset_index(), "texture_pairs_detail")
print("No identity and any identity, smoothed only")
print(y.groupby(y.identity_pct_rotate.gt(0)).ber_rotate.agg(["size", "mean"]))
