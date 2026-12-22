"""Summaries from locked decisions, by host cluster. No fitting on panel outcomes."""

from pathlib import Path
import csv
import json
import hashlib
import statistics as stat
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest

BASE = Path(__file__).resolve().parents[1] / "outputs/ctf5_phase2"
D = BASE / "heldout"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(f):
    with f.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def save(f, rows):
    with (D / (f + ".csv")).open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def k(r):
    return r["image"], r["watermark"]


def ident(r):
    return k(r) + (int(r["alpha"]),)


def avg(it):
    return stat.mean(list(it))


cfg = json.loads((BASE / "protocol.json").read_text())
env = json.loads((D / "environment.json").read_text())
assert (
    sha(BASE / "replay/frozen_choices.csv") == env["frozen"]
    and sha(D / "heldout.csv") == env["heldout_sha256"]
)
for path, h in env["inputs"].items():
    assert sha(BASE / path) == h
conditions = list(env["test"])
assert len(conditions) == 8
data = defaultdict(dict)
for r in read(D / "heldout.csv"):
    assert (
        float(r["BER_pct"]) == int(r["errors"]) * 100 / 4096
        and 0 <= float(r["NC"]) <= 1 + 1e-12
    )
    assert r["condition"] not in data[ident(r)]
    data[ident(r)][r["condition"]] = r
surface = {ident(r): r for r in read(BASE / "scan/surface.csv")}
assert len(data) == 2160 and set(data) == set(surface)
panel = {}
for idx, part in data.items():
    s = surface[idx]
    assert set(part) == set(conditions) and all(
        r["marked_sha256"] == s["marked_sha256"] for r in part.values()
    )
    scores = {c: float(part[c]["BER_pct"]) for c in conditions}
    p = avg(scores.values())
    panel[idx] = dict(
        J=float(s["J"]),
        PSNR=float(s["clean_psnr"]),
        SSIM=float(s["clean_ssim"]),
        clean=100 * float(s["clean_ber"]),
        BER5=100 * float(s["attack_ber"]),
        BER8=p,
        NC8=avg(float(r["NC"]) for r in part.values()),
        **scores,
    )
save(
    "surface_panel",
    [dict(image=i, watermark=w, alpha=a, **panel[i, w, a]) for i, w, a in sorted(panel)],
)
fields = list(next(iter(panel.values())))
keys = sorted({idx[:2] for idx in data})
hosts = sorted({i for i, w in keys})
assert len(hosts) == 30 and keys == [(i, w) for i in hosts for w in ("cict", "ctu")]
info = cfg["inference"]
ix = np.random.default_rng(info["seed"]).integers(0, 30, (info["bootstrap"], 30))


def boot(v):
    d = np.asarray(v).reshape(30, 2).mean(1)
    pos = int(sum(d > 1e-12))
    neg = int(sum(d < -1e-12))
    lo, hi = np.quantile(d[ix].mean(1), [0.025, 0.975])
    return dict(delta=d.mean(), lo=lo, hi=hi, pos=pos, ties=30 - pos - neg, neg=neg)


def stats(values):
    rows = list(values)
    return {f: avg(x[f] for x in rows) for f in fields}


def scope(logo):
    return [key for key in keys if logo == "both" or key[1] == logo]


profiles = []
for logo in ("both", "cict", "ctu"):
    K = scope(logo)
    for a in range(85, 121):
        vals = [panel[i, w, a] for i, w in K]
        sd = {
            f + "_host_sd": np.std(
                np.array([z[f] for z in vals]).reshape(30, -1).mean(1), ddof=1
            )
            for f in fields
        }
        profiles.append(dict(logo=logo, alpha=a, **stats(vals), **sd))
save("by_alpha", profiles)
search = defaultdict(lambda: defaultdict(list))
sens = defaultdict(dict)
joined = []
for r in read(BASE / "replay/frozen_choices.csv"):
    key = k(r)
    idx = ident(r)
    assert (
        r["marked_sha256"] == surface[idx]["marked_sha256"]
        and float(r["J_full"]) == panel[idx]["J"]
    )
    m = r["method"]
    b = int(r["budget"])
    if r["source"] == "search":
        if m in ["Grid", "TPE2", "Random", "Brent", "TPE10_control"]:
            m = m + "_" + str(b)
        search[m][key].append(idx[2])
    else:
        assert key not in sens[b, m]
        sens[b, m][key] = idx[2]
    joined.append(dict(**r, **panel[idx]))
assert len(joined) == 12480
save("scored_choices", joined)
by_method = {}
methods = []
per_pair = []
for m, y in search.items():
    count = 30 if m.startswith(("Random", "TPE")) else 1
    assert all(len(y[key]) == count for key in keys)
    by_method[m] = {}
    for key in keys:
        x = stats(panel[key + (a,)] for a in y[key])
        by_method[m][key] = x
        per_pair.append(
            dict(image=key[0], watermark=key[1], method=m, alpha_mean=avg(y[key]), **x)
        )
    for logo in ("both", "cict", "ctu"):
        K = scope(logo)
        methods.append(
            dict(
                method=m,
                logo=logo,
                seeds_or_reps=count,
                alpha_mean=avg(avg(y[key]) for key in K),
                **stats(by_method[m][key] for key in K),
            )
        )
save("methods", methods)
save("by_pair", per_pair)
paired = []
for m, y in by_method.items():
    if m == "CTF-5":
        continue
    for f in ("J", "PSNR", "clean", "BER5", "BER8", "NC8"):
        effect = boot([by_method["CTF-5"][key][f] - y[key][f] for key in keys])
        row = dict(comparison="CTF-5 minus " + m, metric=f, **effect, p_sign="", p_holm="")
        if m == "Grid_5" and f in ("J", "BER8"):
            n = effect["pos"] + effect["neg"]
            row["p_sign"] = (
                binomtest(effect["pos"], n, 0.5, alternative="two-sided").pvalue if n else 1.0
            )
        paired.append(row)
primary = sorted([r for r in paired if r["p_sign"] != ""], key=lambda r: r["p_sign"])
assert len(primary) == 2
primary[0]["p_holm"] = min(1, 2 * primary[0]["p_sign"])
primary[1]["p_holm"] = max(primary[0]["p_holm"], primary[1]["p_sign"])
save("paired_summary", paired)
print("PRIMARY", primary)
ctf = by_method["CTF-5"]
bycond = []
for c in conditions:
    for logo in ["both", "cict", "ctu"]:
        K = scope(logo)
        records = [data[key + (search["CTF-5"][key][0],)][c] for key in K]
        nums = np.array([float(r["BER_pct"]) for r in records])
        h = nums.reshape(30, -1).mean(1)
        lo, hi = np.quantile(h[ix].mean(1), [0.025, 0.975])
        bycond.append(
            dict(
                condition=c,
                logo=logo,
                n=len(K),
                BER_pct=nums.mean(),
                lo=lo,
                hi=hi,
                host_sd=np.std(h, ddof=1),
                median_pair=np.median(nums),
                max_pair=max(nums),
                NC=avg(float(r["NC"]) for r in records),
                unchanged=sum(int(r["unchanged"]) for r in records),
                zero_output=sum(int(r["zero_output"]) for r in records),
            )
        )
save("ctf_by_condition", bycond)
details = []
summary = []
for (b, m), choices in sens.items():
    assert len(choices) == 60 and b in (5, 36)
    baseline = sens[b, "baseline"]
    assert all(
        search["CTF-5" if b == 5 else "Full_36"][key][0] == baseline[key] for key in keys
    )
    deltas = {}
    for key in keys:
        a0, a = baseline[key], choices[key]
        v0, v = panel[key + (a0,)], panel[key + (a,)]
        dt = {f: v[f] - v0[f] for f in fields}
        deltas[key] = dict(da=a - a0, **dt)
        details.append(
            dict(
                image=key[0],
                watermark=key[1],
                budget=b,
                scenario=m,
                alpha=a,
                alpha_base=a0,
                **deltas[key],
            )
        )
    for logo in ["both", "cict", "ctu"]:
        K = scope(logo)
        da = np.array([deltas[key]["da"] for key in K])
        q1, q2, q3 = np.quantile(abs(da), [0.25, 0.5, 0.75])
        ber = np.array([deltas[key]["BER8"] for key in K]).reshape(30, -1).mean(1)
        lo, hi = np.quantile(ber[ix].mean(1), [0.025, 0.975])
        summary.append(
            dict(
                budget=b,
                scenario=m,
                logo=logo,
                n=len(K),
                changed=sum(da != 0),
                up=sum(da > 0),
                down=sum(da < 0),
                alpha=avg(choices[key] for key in K),
                abs_q1=q1,
                abs_med=q2,
                abs_q3=q3,
                BER8=avg(panel[key + (choices[key],)]["BER8"] for key in K),
                delta_BER8_lo=lo,
                delta_BER8_hi=hi,
                **{"delta_" + f: avg(deltas[key][f] for key in K) for f in fields},
            )
        )
save("sensitivity_by_pair", details)
save("sensitivity_summary", summary)


def show(r, fields):
    return " ".join(f"{r[f]:.5f}" for f in fields.split())


for r in methods:
    if (r["logo"] == "both" or r["method"] == "CTF-5") and not r["method"].startswith("TPE10"):
        print(r["method"], r["logo"], show(r, "J PSNR clean BER5 BER8 NC8"))
for r in bycond[::3]:
    print(r["condition"], show(r, "BER_pct NC lo hi max_pair"))
for r in summary:
    if r["logo"] == "both" and r["budget"] == 5:
        opt = next(
            x
            for x in summary
            if x["budget"] == 36 and x["scenario"] == r["scenario"] and x["logo"] == "both"
        )
        print(
            r["scenario"],
            r["changed"],
            show(r, "delta_PSNR BER8 delta_BER8 delta_BER8_lo delta_BER8_hi"),
            opt["changed"],
            round(opt["delta_BER8"], 5),
        )
for r in profiles[:36]:
    if r["alpha"] in (85, 94, 102, 110, 120):
        print(r["alpha"], show(r, "PSNR clean BER5 BER8"))
print("Unchanged, zeros", env["unchanged"], env["zero_output"])
print(
    "Increasing steps in mean BER8",
    sum(r["BER8"] > s["BER8"] for r, s in zip(profiles[1:36], profiles[:35])),
)
print(
    "Endpoint delta",
    boot([panel[k0 + (120,)]["BER8"] - panel[k0 + (85,)]["BER8"] for k0 in keys]),
)
