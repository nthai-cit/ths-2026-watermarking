"""Score fixed diagnostic. No validation claim is made for the decision threshold."""

from rd_stats import D, ROOT, colors, jread, np, pd, plot, plt, save, summary
from scipy.stats import beta

r = D / "presence"
protocol = jread(r / "protocol.json")
t = pd.concat([pd.read_csv(f) for f in sorted((r / "pairs").glob("*.csv"))], ignore_index=True)
assert len(t) == 60 * 1037
assert ((t.errors <= 409) == t.accepted).all()
assert t.groupby(["image", "watermark"]).size().eq(1037).all()
assert not t.duplicated(["image", "watermark", "category", "source", "seed"]).any()
save(t, "presence_all")
rows = []
for name, df in [("both", t), *list(t.groupby("watermark"))]:
    for typ, g in df.groupby("category"):
        count = g.groupby("image").accepted.max()
        n = len(count)
        h = int(count.sum())
        rows.append(
            dict(
                mark=name,
                category=typ,
                observations=len(g),
                accepted=int(g.accepted.sum()),
                rate_pct=100 * g.accepted.mean(),
                hosts=n,
                hosts_any=h,
                host_upper95=100 * beta.ppf(0.95, h + 1, n - h) if h < n else 100,
                ber=g.ber.mean(),
                ber_min=g.ber.min(),
                ber_p05=g.ber.quantile(0.05),
                ber_median=g.ber.median(),
                ber_p95=g.ber.quantile(0.95),
                ber_max=g.ber.max(),
                nc=g.nc.mean(),
                nc_min=g.nc.min(),
                nc_p05=g.nc.quantile(0.05),
                nc_median=g.nc.median(),
                nc_p95=g.nc.quantile(0.95),
                nc_max=g.nc.max(),
            )
        )
a = pd.DataFrame(rows)
save(a, "presence_summary")
print(
    a[a.mark == "both"][
        [
            "category",
            "observations",
            "accepted",
            "rate_pct",
            "hosts_any",
            "ber",
            "ber_min",
            "nc",
            "nc_max",
        ]
    ]
    .round(4)
    .to_string(index=False)
)
sweep = []
for k in protocol["exploratory_thresholds_pct"]:
    for name, z in t.groupby("category"):
        accepted = z.ber.le(k)
        sweep.append(
            dict(
                threshold_pct=k,
                category=name,
                n=len(z),
                accepted=int(accepted.sum()),
                rate=100 * accepted.mean(),
                hosts_any=accepted.groupby(z.image).max().sum(),
            )
        )
save(pd.DataFrame(sweep), "presence_sensitivity")
# Same decision on the full 239-condition test. Individual noisy trials are averaged within a setting.
all_data = pd.read_csv(ROOT / "new_paper/supplementary/Table_S2.csv")
all_data["accepted_pct"] = 100 * all_data.SIFT_errors.le(409)
p = all_data.groupby(["image", "watermark", "attack"]).accepted_pct.mean().reset_index()
p = p[p.attack.ne("Original_No_Attack")]
assert len(p) == 60 * 239
save(summary(p, ["attack"], ["accepted_pct"]), "presence_positive_239")
print("mean positive over 239", p.accepted_pct.mean())
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
for i, (k, label) in enumerate(
    [
        ("clean", "Correct logo, clean image"),
        ("unmarked", "Unmarked image"),
        ("wrong_seed", "Wrong seed"),
        ("different_host", "Different host"),
        ("other_logo", "Different logo"),
    ]
):
    g = t[t.category.eq(k)]
    for a0, field in zip(ax, ["ber", "nc"]):
        x = np.sort(g[field])
        a0.step(x, np.arange(1, len(x) + 1) / len(x), color=colors[i], label=label, lw=1.8)
ax[0].axvline(10, color="#172d3a", ls=":", lw=1)
ax[0].set_xlabel("BER (%)")
ax[1].set_xlabel("NC")
ax[0].set_ylabel("Cumulative proportion")
ax[1].legend(loc="upper left", fontsize=8)
for a0 in ax:
    a0.grid(alpha=0.22)
plot(fig, "logo_agreement")
