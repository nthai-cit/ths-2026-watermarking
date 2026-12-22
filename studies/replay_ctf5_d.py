"""Replay optimizers against the verified configuration D surface. No held-out data."""

import os
import csv
import json
import sys
import platform
import hashlib
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy
import optuna
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/ctf5_phase2"
SCAN = BASE / "scan"
OUT = BASE / "replay"
sys.path.insert(0, str(ROOT / "code_wtm01/code_wtm01"))
from models import ctf5

optuna.logging.set_verbosity(optuna.logging.ERROR)
proto = json.loads((BASE / "protocol.json").read_text())
pr = proto["alpha"]
tol = pr["numeric_tolerance"]
target = pr["primary_target_gap"]
alphas = list(range(85, 121))
seeds = list(range(42, 72))
assert pr["optimizer_seeds"] == [42, 71] and pr["budget"] == [5, 10] and pr["tpe_startup"] == 2
assert (pr["start"], pr["end_inclusive"], pr["step"]) == (85, 120, 1)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    with f.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def key(r):
    return r["image"], r["watermark"]


def load():
    env = json.loads((SCAN / "environment.json").read_text())
    assert __debug__ and env["protocol_sha256"] == sha(BASE / "protocol.json")
    for p, h in env["source_sha256"].items():
        assert sha(ROOT / p) == h
    data = defaultdict(dict)
    for r in read(SCAN / "surface.csv"):
        data[key(r)][int(r["alpha"])] = {
            k: float(v)
            for k, v in r.items()
            if k not in ["image", "watermark", "marked_sha256"]
        }
    assert len(data) == 60 and all(sorted(d) == alphas for d in data.values())
    return data


def replay(arg):
    k, rows = arg
    image, logo = k
    traces = []
    choices = []

    def score(a):
        return rows[a]["J"]

    def record(method, n, seq, seed="", reason="budget"):
        meta = dict(image=image, watermark=logo, method=method, budget=n, seed=seed)
        seen = set()
        best = None
        vals = []
        hits = []
        assert 0 < len(seq) <= n
        for i, (raw, a, phase) in enumerate(seq, 1):
            if best is None or score(a) > score(best):
                best = a
            vals.append(
                dict(
                    **meta,
                    trial=i,
                    phase=phase,
                    request=raw,
                    alpha=a,
                    duplicate=int(a in seen),
                    J=score(a),
                    incumbent=best,
                    J_best=score(best),
                )
            )
            seen.add(a)
        optimum = max(score(a) for a in alphas)
        for r in vals:
            r["gap"] = optimum - r["J_best"]
            if r["gap"] <= target + tol:
                hits.append(r["trial"])
        traces.extend(vals)
        m = rows[best]
        gap = optimum - score(best)
        choices.append(
            dict(
                **meta,
                requests=len(seq),
                unique=len(seen),
                stop=reason,
                alpha=best,
                J=score(best),
                gap=gap,
                exact=int(gap <= tol),
                near=int(gap <= target + tol),
                first_near=hits[0] if hits else "",
                PSNR=m["clean_psnr"],
                SSIM=m["clean_ssim"],
                BER_clean_pct=m["clean_ber"] * 100,
                BER5_pct=m["attack_ber"] * 100,
            )
        )

    winner, trials = ctf5.search(lambda a: dict(J=score(a)))
    record("CTF-5", 5, [(r["alpha"], r["alpha"], r["phase"]) for r in trials])
    assert choices[-1]["alpha"] == winner["alpha"]
    for n in (5, 10):
        grid = np.rint(np.linspace(85, 120, n)).astype(int).tolist()
        record("Grid", n, [(a, a, "grid") for a in grid])
        seq = []

        def neg(x):
            a = int(np.rint(x))
            seq.append((float(x), a, "bounded"))
            return -score(a)

        res = minimize_scalar(
            neg, bounds=(85, 120), method="bounded", options={"maxiter": n, "xatol": 1e-5}
        )
        assert len(seq) == res.nfev and res.status in (0, 1)
        record("Brent", n, seq, reason=str(res.message))
    for seed in seeds:
        runs = {}
        for method in ("Random", "TPE2", "TPE10_control"):
            sampler = (
                optuna.samplers.RandomSampler(seed=seed)
                if method == "Random"
                else optuna.samplers.TPESampler(
                    seed=seed, n_startup_trials=2 if method == "TPE2" else 10
                )
            )
            study = optuna.create_study(direction="maximize", sampler=sampler)
            seq = []
            for i in range(10):
                trial = study.ask()
                a = trial.suggest_int("alpha", 85, 120)
                study.tell(trial, score(a))
                phase = (
                    "random"
                    if method == "Random"
                    else ("startup" if i < (2 if method == "TPE2" else 10) else "model")
                )
                seq.append((a, a, phase))
                if i + 1 in (5, 10):
                    record(method, i + 1, seq, seed)
                    assert choices[-1]["alpha"] == study.best_params["alpha"]
            runs[method] = [v[1] for v in seq]
        assert (
            runs["Random"] == runs["TPE10_control"] and runs["TPE2"][:2] == runs["Random"][:2]
        )
    return traces, choices


def main():
    OUT.mkdir(exist_ok=True)
    data = load()
    traces, choices = [], []
    with ProcessPoolExecutor(min(6, int(os.environ.get("WM_WORKERS", "2")))) as pool:
        for i, (t, c) in enumerate(pool.map(replay, sorted(data.items())), 1):
            traces.extend(t)
            choices.extend(c)
            if i % 10 == 0:
                print(i, "pairs", len(choices), "budget results", flush=True)
    assert len(choices) == 60 * (5 + 30 * 6)
    checks = {key(r): r for r in read(SCAN / "pair_best.csv")}
    for r in choices:
        if r["method"] in ("CTF-5", "Grid"):
            field = "CTF-5" if r["method"] == "CTF-5" else "Grid_" + str(r["budget"])
            assert r["alpha"] == int(checks[key(r)][field])
    write("search_trace", traces)
    write("search_choices", choices)
    env = dict(
        python=platform.python_version(),
        optuna=optuna.__version__,
        scipy=scipy.__version__,
        numpy=np.__version__,
        scripts={
            str(Path(__file__).name): sha(Path(__file__)),
            "ctf5.py": sha(Path(ctf5.__file__)),
        },
        inputs={
            str(f.relative_to(BASE)): sha(f)
            for f in [
                BASE / "protocol.json",
                SCAN / "surface.csv",
                SCAN / "condition_scores.csv",
                SCAN / "environment.json",
                SCAN / "pair_best.csv",
            ]
        },
        trace_rows=len(traces),
        budget_results=len(choices),
        seeds=seeds,
        random_matches_startup_control=True,
        note="Separate studies per method, seed and pair. Stochastic budgets 5 and 10 share the first five trials, counted in both trace blocks. No elapsed time measured.",
    )
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))
    print(len(traces), "trace rows verified")


if __name__ == "__main__":
    main()

# Shared dependencies imported explicitly by the study workers.
__all__ = ["Path", "ctf5", "defaultdict", "json", "minimize_scalar", "np", "optuna"]
