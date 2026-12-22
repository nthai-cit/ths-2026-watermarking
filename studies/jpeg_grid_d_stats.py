"""Summarize paired D results by host. Compatible with the same environment as jpeg_grid_current_d."""

from jpeg_grid_current_d import DST, read, save, QS, np
from scipy.stats import binomtest
import collections

data = read(DST / "results.csv")
checks = read(DST / "native_checks.csv")
sites = read(DST / "sites.csv")
lookup = {(r["image"], r["watermark"], r["arm"], int(r["q"])): r for r in data}
names = sorted({r["image"] for r in data})
logos = ["cict", "ctu"]
assert len(names) == 30 and len(data) == len(lookup) == 960 and len(checks) == 480
for r in read(DST / "pilot" / "results.csv"):
    assert r == lookup[r["image"], r["watermark"], r["arm"], int(r["q"])]
for image in names:
    points = [
        [
            {k: v for k, v in x.items() if k not in ("watermark", "alpha")}
            for x in sites
            if x["watermark"] == w and x["image"] == image
        ]
        for w in logos
    ]
    assert points[0] == points[1]
    for w in logos:
        group = [lookup[image, w, arm, q] for arm in ["off", "on"] for q in QS]
        assert len({(r["alpha"], r["n_paired"]) for r in group}) == 1
        assert len(points[0]) == int(group[0]["n_paired"])
        for row in group:
            assert (
                abs(float(row["mae_both"]) - (float(row["mae_hl"]) + float(row["mae_lh"])) / 2)
                < 1e-10
            )
            assert int(row["errors"]) * 100 / 4096 == float(row["ber_pct"])
            assert 0 <= float(row["nc"]) <= 1.0000001
            if row["q"] == "0":
                assert float(row["flip_pct_both"]) == float(row["mae_both"]) == 0
groups = {str(q): [q] for q in QS}
groups.update(JPEG7=QS[1:], outside_50_70=[40, 60, 80, 90, 100], Q40_70=QS[1:5], Q80_100=QS[5:])
rng = np.random.default_rng(20261223)
boot = rng.multinomial(30, [1 / 30] * 30, size=20000) / 30
summary = []
paired = []
metrics = [
    "ber_pct",
    "nc",
    "direct_ber_pct",
    "mae_both",
    "mae_hl",
    "mae_lh",
    "flip_pct_both",
    "flip_pct_hl",
    "flip_pct_lh",
    "rmse_both",
    "rmse_hl",
    "rmse_lh",
    "psnr",
    "ssim",
]
for label, qlist in groups.items():
    for logo in ["both", *logos]:
        ws = logos if logo == "both" else [logo]
        mat = np.array(
            [
                [
                    [
                        [float(lookup[n, w, arm, q][m]) for m in metrics]
                        for w in ws
                        for q in qlist
                    ]
                    for arm in ["off", "on"]
                ]
                for n in names
            ]
        ).mean(axis=2)
        off, on = mat[:, 0], mat[:, 1]
        delta = on - off
        ci = np.quantile(boot @ delta, [0.025, 0.975], axis=0)
        for j, m in enumerate(metrics):
            if label != "0" and m in ["psnr", "ssim"]:
                continue
            d = delta[:, j]
            neg = int((d < -1e-12).sum())
            pos = int((d > 1e-12).sum())
            p = binomtest(neg, neg + pos).pvalue if neg + pos else 1.0
            summary.append(
                dict(
                    group=label,
                    logo=logo,
                    metric=m,
                    off=off[:, j].mean(),
                    on=on[:, j].mean(),
                    delta=d.mean(),
                    low=ci[0, j],
                    high=ci[1, j],
                    negative=neg,
                    tie=30 - neg - pos,
                    positive=pos,
                    p_sign=p,
                    p_holm_24="",
                )
            )
        if logo == "both":
            for n, row in zip(names, delta):
                paired.append(dict(group=label, image=n, **dict(zip(metrics, row))))
tests = sorted(
    [
        r
        for r in summary
        if r["logo"] == "both"
        and r["group"] in ["JPEG7", *map(str, QS[1:])]
        and r["metric"] in ["mae_both", "ber_pct", "flip_pct_both"]
    ],
    key=lambda r: r["p_sign"],
)
assert len(tests) == 24
prev = 0.0
for i, r in enumerate(tests):
    prev = max(prev, min(1.0, (24 - i) * r["p_sign"]))
    r["p_holm_24"] = prev
save(DST / "summary.csv", summary)
save(DST / "delta_by_host.csv", paired)
ss = [s for s in sites if s["watermark"] == "cict"]
print(
    "ROI:",
    len(ss),
    "already aligned:",
    sum(int(s["already_aligned"]) for s in ss),
    "native equivalent:",
    sum(int(r["paired_equals_native"]) for r in checks if r["attack"] == "Original_No_Attack"),
)
print(collections.Counter(s["n_paired"] for s in ss if s["rank"] == "0"))
print(
    "layout changed",
    [
        (r["image"], r["n_native"], r["n_paired"])
        for r in checks
        if r["paired_equals_native"] == "0"
        and r["watermark"] == "cict"
        and r["attack"] == "Original_No_Attack"
    ],
)
print("group metric off on delta low high negative ties positive Holm")
for r in summary:
    if r["logo"] == "both" and (
        r["metric"] in ("ber_pct", "mae_both", "flip_pct_both")
        or (
            r["group"] in ["0", "JPEG7", "80"]
            and r["metric"] in ["mae_hl", "mae_lh", "nc", "psnr", "ssim", "direct_ber_pct"]
        )
    ):
        print(
            r["group"],
            r["metric"],
            *(
                round(r[k], 5)
                for k in ["off", "on", "delta", "low", "high", "negative", "tie", "positive"]
            ),
            r["p_holm_24"],
        )
