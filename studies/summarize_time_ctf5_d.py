"""Verify and aggregate CPU measurements. Pass --partial to report finished blocks only."""

from pathlib import Path
from collections import defaultdict
from statistics import mean, median
import hashlib
import csv
import json
import sys
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "outputs/ctf5_phase2"
DIR = BASE / "timing"
partial = "--partial" in sys.argv
OUT = DIR / "interim" if partial else DIR
OUT.mkdir(exist_ok=True)
env = json.loads((DIR / "machine.json").read_text(encoding="utf8"))
proto = json.loads((BASE / "protocol.json").read_text())


def read(f):
    with f.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def pair(r):
    return r["image"], r["watermark"]


def key(r):
    return pair(r), r["method"], int(r["budget"]), r["seed"]


def label(r):
    return (
        "CTF-5"
        if r["method"] == "CTF-5"
        else ("BO-TPE" if r["method"] == "TPE2" else r["method"]) + " " + str(r["budget"])
    )


def groups(rows, f):
    g = defaultdict(list)
    for r in rows:
        g[f(r)].append(r)
    return g


def stats(values):
    z = np.asarray(values)
    if len(z) == 0:
        return dict(mean="", q1="", median="", q3="")
    q1, mid, q3 = np.quantile(z, [0.25, 0.5, 0.75])
    return dict(mean=z.mean(), q1=q1, median=mid, q3=q3)


def pref(name, values):
    return {name + "_" + f: v for f, v in stats(values).items()}


methods = ["CTF-5"] + [
    m + " " + str(b) for b in (5, 10) for m in ("Grid", "BO-TPE", "Random", "Brent")
]
components = [
    "prep_s",
    "loop_s",
    "select_s",
    "final_prep_s",
    "final_s",
    "total_s",
    "clean_s",
    "jpeg80_s",
    "rotate30_s",
    "eval_sum_s",
    "loop_other_s",
]
info = [
    "index",
    "stamp",
    "image",
    "watermark",
    "height",
    "width",
    "nroi",
    "method",
    "budget",
    "seed",
    "rep",
]
timed = []
trials = []
ref = {key(r): r for r in read(BASE / "replay/search_choices.csv")}
assert env["trace"] == sha(BASE / "replay/search_trace.csv")
assert env["script"] in (
    "9f67f983e7983b98fefb76dd6b7209df73781028047d47523e2b4c0bcf0cafbc",
    sha(Path(__file__).with_name("time_ctf5_d.py")),
)
logs = defaultdict(list)
for r in read(BASE / "replay/search_trace.csv"):
    if r["seed"] in ("", "42", "43", "44"):
        logs[key(r)].append(r)
marks = {
    (pair(r), int(r["alpha"])): r["marked_sha256"] for r in read(BASE / "scan/surface.csv")
}
known = {}
files = sorted((DIR / "records").glob("*.json"))
if not partial:
    assert len(files) == 1620
for index, f in enumerate(files[: len(files) // 9 * 9], 1):
    r = json.loads(f.read_text())
    assert r["index"] == index and r["signature"] == env["signature"]
    assert r["seed"] == (str(41 + r["rep"]) if r["method"] in ("TPE2", "Random") else "")
    assert r["marked"] == marks[pair(r), r["alpha"]]
    ck = (pair(r), r["alpha"])
    assert known.setdefault(ck, r["bits"]) == r["bits"]
    assert r["select_s"] >= r["loop_s"] + r["prep_s"] and r["final_s"] >= r["final_prep_s"]
    assert abs(r["total_s"] - r["select_s"] - r["final_s"]) < 1e-9
    assert all(r[n] > 0 for n in components[:-2])
    meta = {n: r[n] for n in info}
    row = {
        **meta,
        "label": label(r),
        "alpha": r["alpha"],
        "J": r["J"],
        "Jstar": r["Jstar"],
        "gap": r["Jstar"] - r["J"],
    }
    history = r["history"]
    re = ref[key(r)]
    assert len(history) == r["budget"] == len(logs[key(r)])
    assert float(re["J"]) == r["J"] and int(re["alpha"]) == r["alpha"]
    early = {}
    top = -np.inf
    prev = 0
    for t, b in zip(history, logs[key(r)]):
        assert t["J"] == float(b["J"]) and t["alpha"] == int(b["alpha"])
        assert t["loop_elapsed_s"] > prev and t["select_elapsed_s"] <= r["select_s"]
        prev = t["loop_elapsed_s"]
        top = max(top, t["J"])
        gap = r["Jstar"] - top
        assert abs(gap - float(b["gap"])) < 1e-12
        trials.append(dict(**meta, **t, J_best=top, gap=gap, duplicate=b["duplicate"]))
        for name, cut in [("near", 0.001), ("exact", 0)]:
            if gap <= cut + 1e-12:
                early.setdefault(name, t)
    for name in ["near", "exact"]:
        t = early.get(name, {})
        assert int(bool(t)) == int(re[name])
        row.update(
            {
                name: int(bool(t)),
                name + "_trial": t.get("trial", ""),
                name + "_loop_s": t.get("loop_elapsed_s", ""),
                name + "_select_s": t.get("select_elapsed_s", ""),
            }
        )
    assert str(row["near_trial"]) == re["first_near"]
    row["distinct"] = int(re["unique"])
    r["eval_sum_s"] = sum(t["eval_s"] for t in history)
    r["loop_other_s"] = r["loop_s"] - r["eval_sum_s"]
    assert r["loop_other_s"] >= 0
    timed.append(
        dict(
            **row,
            **{n: r[n] for n in components},
            marked_sha256=r["marked"],
            **{n + "_sha256": v for n, v in r["bits"].items()},
        )
    )
for i in range(0, len(timed), 9):
    assert {r["label"] for r in timed[i : i + 9]} == set(methods) and len(
        {(pair(r), r["rep"]) for r in timed[i : i + 9]}
    ) == 1
if not partial:
    assert len(trials) == 11700
write("timing_trials", trials)
write("runtime_runs", timed)
bp = []
for (k, m), rows in groups(timed, lambda r: (pair(r), r["label"])).items():
    if not partial:
        assert sorted(r["rep"] for r in rows) == [1, 2, 3]
    meta = {
        n: rows[0][n]
        for n in ["image", "watermark", "height", "width", "nroi", "label", "budget"]
    }
    bp.append(
        dict(
            **meta,
            reps=len(rows),
            **{
                n: mean(r[n] for r in rows)
                for n in components + ["J", "gap", "near", "exact", "distinct"]
            },
            **{n + "_median": median(r[n] for r in rows) for n in components},
        )
    )
write("runtime_by_pair", bp)
res = []
targets = []
for logo in ("both", "cict", "ctu"):
    for m in methods:
        g = [r for r in bp if r["label"] == m and logo in ("both", r["watermark"])]
        if not g:
            continue
        row = dict(logo=logo, label=m, pairs=len(g), runs=sum(r["reps"] for r in g))
        for n in components + ["gap", "J", "distinct"]:
            row.update(pref(n, [r[n] for r in g]))
        res.append(row)
        rr = [r for r in timed if r["label"] == m and logo in ("both", r["watermark"])]
        for name in ["near", "exact"]:
            ok = [r for r in rr if r[name]]
            fail = [r for r in rr if not r[name]]
            targets.append(
                dict(
                    logo=logo,
                    label=m,
                    target=name,
                    n=len(rr),
                    hits=len(ok),
                    misses=len(fail),
                    rate=len(ok) / len(rr),
                    **pref("hit_trial", [r[name + "_trial"] for r in ok]),
                    **pref("hit_loop_s", [r[name + "_loop_s"] for r in ok]),
                    **pref("hit_select_s", [r[name + "_select_s"] for r in ok]),
                    **pref("miss_select_s", [r["select_s"] for r in fail]),
                    **pref("miss_loop_s", [r["loop_s"] for r in fail]),
                )
            )
write("timing_summary", res)
write("time_targets", targets)
print(
    "Checked", len(timed), "runs,", len(trials), "queries,", len(known), "distinct (pair,alpha)"
)
for r, t in zip(res[:9], targets[:18:2]):
    print(
        r["label"],
        *[round(r[n + "_mean"], 5) for n in components[:9]],
        "near",
        t["hits"],
        t["n"],
        t["hit_select_s_median"],
    )
if not partial:
    b = {(pair(r), r["label"]): r for r in bp}
    hosts = sorted(set(k[0] for k, m in b))
    assert len(hosts) == 30 and len(bp) == 540
    inf = proto["inference"]
    idx = np.random.default_rng(inf["seed"]).integers(
        0, len(hosts), (inf["bootstrap"], len(hosts))
    )
    contrasts = []
    for m in methods[1:]:
        for n in ["select_s", "total_s", "loop_s", "clean_s", "gap", "near"]:

            def host(x, name):
                return mean(b[(x, logo_id), name][n] for logo_id in ["ctu", "cict"])

            d = np.array([host(x, "CTF-5") - host(x, m) for x in hosts])
            lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
            contrasts.append(
                dict(
                    comparator=m,
                    metric=n,
                    ctf_minus_other=d.mean(),
                    lo=lo,
                    hi=hi,
                    neg=sum(d < -1e-12),
                    tie=sum(abs(d) <= 1e-12),
                    pos=sum(d > 1e-12),
                )
            )
    write("paired_time", contrasts)
    print("All checks passed.")
