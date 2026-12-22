"""Preflight only. Check stored D scores against the current code, without re-embedding."""

import csv
import hashlib
import json
import sys
import inspect
import platform
from pathlib import Path
from collections import Counter
import cv2
import optuna
import numpy as np
import scipy
import pywt

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "code_wtm01/code_wtm01"))
from models import ctf5

base = root / "outputs/config_d_verification"
supp = root / "new_paper/supplementary"
out = root / "outputs/ctf5_phase2"
out.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


env = json.loads((base / "environment.json").read_text())
source = {k: sha(root / k) for k in env["sha256"] if k.endswith(".py")}
assert len(source) == 4 and all(env["sha256"][k] == v for k, v in source.items())
data = read(base / "quality.csv")
hosts = read(supp / "hosts.csv")
S7 = read(supp / "Table_S7.csv")
assert len(S7) == 239 and sum(x["in_search"] == "1" for x in S7) == 5
assert set((r["image"], r["watermark"]) for r in data) == {
    (h["image"], w) for h in hosts for w in ("cict", "ctu")
}
assert len(data) == 60 and len(hosts) == 30
alpha = Counter()
mn = []
loghash = {}
for r in data:
    name, wm = r["image"], r["watermark"]
    path = base / "trials" / f"new_{name}_{wm}.json"
    loghash[path.name] = sha(path)
    trials = json.loads(path.read_text())
    lookup = {}
    assert len(trials) == 5
    for t in trials:
        c = t["conditions"]
        assert set(c) == {"clean", "jpeg70", "jpeg50", "saltpepper005", "rotate5", "center25"}
        means = {k: float(np.mean([x[k] for x in c.values()])) for k in ["psnr", "nc", "ber"]}
        assert t["means"] == means and abs(ctf5.objective(**means) - t["J"]) < 1e-12
        assert t["roi_count"] == int(r["nroi"])
        mn.append(means)
        lookup[t["alpha"]] = {"J": t["J"]}
    assert len(lookup) == 5
    winner, replay = ctf5.search(lambda a: lookup[a])
    assert [(t["alpha"], t["phase"]) for t in replay] == [
        (t["alpha"], t["phase"]) for t in trials
    ]
    assert winner["alpha"] == float(r["alpha"]) and abs(winner["J"] - float(r["J"])) < 1e-12
    alpha[winner["alpha"]] += 1
result = dict(
    host_count=len(hosts),
    logos=["cict", "ctu"],
    resolutions_HxW=Counter(f"{h['height']}x{h['width']}" for h in hosts),
    pairs_by_roi_count=Counter(r["nroi"] for r in data),
    pairs=len(data),
    alpha_counts=alpha,
    verified_score_queries=len(mn),
    conditions_in_logs=6 * len(mn),
    psnr_penalty_active=sum(x["psnr"] < 38 for x in mn),
    nc_penalty_active=sum(x["nc"] < 0.90 for x in mn),
    range_mean_psnr=[min(x["psnr"] for x in mn), max(x["psnr"] for x in mn)],
    all_conditions=len(S7),
    outside_search=sum(x["in_search"] == "0" for x in S7),
    other_single=sum(x["other_single"] == "1" for x in S7),
    env=dict(
        python=platform.python_version(),
        optuna=optuna.__version__,
        opencv=cv2.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        pywavelets=pywt.__version__,
        TPE_default_startup=inspect.signature(optuna.samplers.TPESampler)
        .parameters["n_startup_trials"]
        .default,
        webp_writer=cv2.haveImageWriter(".webp"),
    ),
)
print(json.dumps(result, indent=2))
result.update(
    source_sha256=source,
    logs_sha256=loghash,
    quality_sha256=sha(base / "quality.csv"),
    catalog_sha256=sha(supp / "Table_S7.csv"),
)
(out / "preflight.json").write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
