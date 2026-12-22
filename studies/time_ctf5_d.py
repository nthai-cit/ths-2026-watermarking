"""Serial CPU timing, production configuration D. Run from project root."""

from study_inputs import (
    manifest,
    inputs,
    ROOT,
    CODE,
    digest,
    cv2,
    np,
    scipy,
    pywt,
    patch,
    contextlib,
    io,
    platform,
    json,
    Path,
    clock,
)
from replay_ctf5_d import (
    ctf5,
    SCAN,
    BASE,
    OUT as REPLAY,
    read,
    load,
    sha,
    key,
    proto,
    optuna,
    minimize_scalar,
)
from collections import defaultdict
import datetime
import psutil
import threadpoolctl
import random
import subprocess
import winreg

pipe = ctf5.pipe
OUT = BASE / "timing"
CACHE = OUT / "records"
METHODS = [("CTF-5", 5)] + [
    (m, b) for b in [5, 10] for m in ["Grid", "Brent", "Random", "TPE2"]
]
PILOT = ["2.1.09", "kodim09", "1.1.08"]
ORDER_SEED = 20261224
SEARCH = ctf5.search
PREP = pipe.prepare_embedding


def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def power():
    return (
        subprocess.check_output(["powercfg", "/GETACTIVESCHEME"])
        .decode(errors="replace")
        .strip()
    )


def device():
    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    ) as h:
        cpu = winreg.QueryValueEx(h, "ProcessorNameString")[0]
    return dict(
        cpu=cpu,
        cores=psutil.cpu_count(logical=False),
        logical=psutil.cpu_count(),
        ram=psutil.virtual_memory().total,
        power=power(),
        os=platform.platform(),
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        pywt=pywt.__version__,
        optuna=optuna.__version__,
        cv_threads=cv2.getNumThreads(),
        cv_backend=[
            line.strip()
            for line in cv2.getBuildInformation().splitlines()
            if "Parallel framework" in line
        ],
        pools=threadpoolctl.threadpool_info(),
        clock=str(__import__("time").get_clock_info("perf_counter")),
    )


def write_atomic(f, obj):
    tmp = f.with_suffix(".part")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8"
    )
    tmp.replace(f)


def measure(host, raw, method, budget, seed, rep):
    # The timer encloses the production preparation, the actual search and final embed.
    history = []
    timings = {}

    def prepare(*args, **kw):
        t = clock()
        p = PREP(*args, **kw)
        timings["prep_s" if not timings else "final_prep_s"] = clock() - t
        return p

    def search(evaluate):
        begin = clock()

        def ask(a, request=None, phase="ctf"):
            before = clock()
            m = evaluate(a)
            after = clock()
            history.append(
                dict(
                    alpha=a,
                    request=float(a if request is None else request),
                    J=m["J"],
                    phase=phase,
                    eval_s=after - before,
                    loop_elapsed_s=after - begin,
                    select_elapsed_s=after - start,
                )
            )
            return m

        if method == "CTF-5":
            answer = SEARCH(ask)
        else:
            trials = []

            def push(a, rawx=None, phase="grid", study=None, tr=None):
                met = ask(a, rawx, phase)
                if study is not None:
                    study.tell(tr, met["J"])
                trials.append(dict(alpha=a, **met))
                end = clock()
                history[-1].update(loop_elapsed_s=end - begin, select_elapsed_s=end - start)
                return -met["J"]

            if method == "Grid":
                for a in np.rint(np.linspace(85, 120, budget)).astype(int).tolist():
                    push(a)
            elif method == "Brent":
                result = minimize_scalar(
                    lambda x: push(int(np.rint(x)), float(x), "bounded"),
                    bounds=(85, 120),
                    method="bounded",
                    options=dict(maxiter=budget, xatol=1e-5),
                )
                assert result.nfev == budget
            else:
                sampler = (
                    optuna.samplers.RandomSampler(seed=seed)
                    if method == "Random"
                    else optuna.samplers.TPESampler(seed=seed, n_startup_trials=2)
                )
                st = optuna.create_study(direction="maximize", sampler=sampler)
                for i in range(budget):
                    tr = st.ask()
                    a = tr.suggest_int("alpha", 85, 120)
                    push(
                        a,
                        None,
                        "random" if method == "Random" else ("startup" if i < 2 else "model"),
                        st,
                        tr,
                    )
            answer = (max(trials, key=lambda r: r["J"]), trials)
        timings["loop_s"] = clock() - begin
        return answer

    with (
        contextlib.redirect_stdout(io.StringIO()),
        patch.object(ctf5, "search", search),
        patch.object(pipe, "prepare_embedding", prepare),
    ):
        start = clock()
        a, j, trials = ctf5.optimize_alpha_ctf5(host, raw, 12, 42, True)
        mid = clock()
        padded, shape = pipe.pad_watermark(raw, color=255)
        wm = (padded > 127).astype(np.uint8)
        iw, _, pos, des, kp = pipe.embed_watermark(host, wm, a, 12, 42)
        ref = (des, kp, a, pos, wm.shape, 42, True)
        end = clock()
        timings.update(select_s=mid - start, final_s=end - mid, total_s=end - start)
        # Distortions are made before starting each recipient timer. No disk I/O or metrics timed.
        tests = [
            ("clean", iw),
            ("jpeg80", pipe.attack_jpeg(iw, 80)),
            ("rotate30", pipe.attack_rotation(iw, 30)),
        ]
        bits = {}
        for name, img in tests[rep - 1 :] + tests[: rep - 1]:
            t = clock()
            decoded = pipe.extract_watermark(img, *ref)
            timings[name + "_s"] = clock() - t
            bits[name] = digest(decoded.tobytes())
    for i, (r, t) in enumerate(zip(history, trials), 1):
        assert r["alpha"] == t["alpha"] and r["J"] == t["J"]
        r["trial"] = i
        if method == "CTF-5":
            r["phase"] = t["phase"]
    return dict(
        alpha=a,
        J=j,
        nroi=len(pos),
        marked=digest(iw.tobytes()),
        bits=bits,
        history=history,
        **timings,
    )


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    assert (
        __debug__
        and pipe is ctf5.pipe
        and Path(pipe.__file__).resolve() == CODE / "models/watermark_pipeline.py"
    )
    data = load()
    items = {key(r): r for r in manifest()}
    env = json.loads((REPLAY / "environment.json").read_text())
    for f, h in env["inputs"].items():
        assert sha(BASE / f) == h
    traces = defaultdict(list)
    for r in read(REPLAY / "search_trace.csv"):
        if r["seed"] in ["", "42", "43", "44"] and r["method"] != "TPE10_control":
            traces[key(r), r["method"], int(r["budget"]), r["seed"]].append(r)
    clean = {
        (key(r), int(r["alpha"])): r["bits_sha256"]
        for r in read(SCAN / "condition_scores.csv")
        if r["condition"] == "clean"
    }
    marks = {(key(r), int(r["alpha"])): r["marked_sha256"] for r in read(SCAN / "surface.csv")}
    oldbits = {}
    for k in data:
        rr = read(ROOT / "outputs/config_d_verification/runs" / ("new_" + "_".join(k) + ".csv"))
        codes = ["Original_No_Attack", "JPEG_Q80", "Rotate_30deg"]
        vals = {r["attack"]: r["bits_sha256"] for r in rr}
        oldbits[k] = {n: vals[c] for n, c in zip(["clean", "jpeg80", "rotate30"], codes)}
    machine = device()
    assert machine["cv_threads"] == 1 and all(p["num_threads"] == 1 for p in machine["pools"])
    signature = dict(
        machine=machine,
        order_seed=ORDER_SEED,
        script=sha(Path(__file__)),
        trace=sha(REPLAY / "search_trace.csv"),
        replay=sha(REPLAY / "environment.json"),
        source=env["inputs"],
        reps=3,
        trial_seeds=proto["alpha"]["timing_seeds"],
    )
    sig = digest(json.dumps(signature, sort_keys=True).encode())
    base = OUT / "machine.json"
    if base.exists():
        assert json.loads(base.read_text(encoding="utf8"))["signature"] == sig, (
            "Configuration changed"
        )
    else:
        write_atomic(base, dict(signature=sig, started=stamp(), **signature))
    rng = random.Random(ORDER_SEED)
    schedule = []
    for rep in range(1, 4):
        order = sorted(data)
        rng.shuffle(order)
        if rep == 1:
            order = sorted(order, key=lambda k: PILOT.index(k[0]) if k[0] in PILOT else 3)
        for k in order:
            ms = METHODS.copy()
            rng.shuffle(ms)
            for m, b in ms:
                seed = str(41 + rep) if m in ["Random", "TPE2"] else ""
                schedule.append((k, m, b, seed, rep))
    # One evaluation with each sampler and all recipient conditions outside the timed runs.
    host, raw = inputs(items[order[0]])
    for m, b in METHODS[:5]:
        measure(host, raw, m, b, 42, 1)
    print("Warmup complete", stamp(), sig[:10], flush=True)
    started = clock()
    done = 0
    for index, (k, m, b, z, rep) in enumerate(schedule, 1):
        path = CACHE / f"{index:04}.json"
        if path.exists():
            r = json.loads(path.read_text())
            assert r["signature"] == sig and (
                key(r),
                r["method"],
                r["budget"],
                r["seed"],
                r["rep"],
            ) == (k, m, b, z, rep)
            continue
        if index % 9 == 1 or done == 0:
            host, raw = inputs(items[k])
        row = measure(host, raw, m, b, int(z or 42), rep)
        log = traces[k, m, b, z]
        assert len(row["history"]) == len(log) == b
        for r, ref in zip(row["history"], log):
            assert (r["alpha"], r["J"], r["phase"]) == (
                int(ref["alpha"]),
                float(ref["J"]),
                ref["phase"],
            ), (index, k, m, r, ref)
            assert abs(r["request"] - float(ref["request"])) < 1e-10
        a = row["alpha"]
        assert a == int(log[-1]["incumbent"]) and row["J"] == float(log[-1]["J_best"])
        assert row["marked"] == marks[k, a] and row["bits"]["clean"] == clean[k, a]
        if m == "CTF-5":
            assert row["bits"] == oldbits[k], (k, row["bits"], oldbits[k])
        record = dict(
            signature=sig,
            index=index,
            image=k[0],
            watermark=k[1],
            height=host.shape[0],
            width=host.shape[1],
            method=m,
            budget=b,
            seed=z,
            rep=rep,
            stamp=stamp(),
            Jstar=max(r["J"] for r in data[k].values()),
            **row,
        )
        write_atomic(path, record)
        done += 1
        if index % 9 == 0:
            status = dict(
                completed=index,
                total=len(schedule),
                rep=rep,
                pair=k,
                elapsed_s=round(clock() - started, 2),
                eta_min=round((clock() - started) / done * (len(schedule) - index) / 60, 1),
                stamp=stamp(),
                power=power(),
            )
            write_atomic(OUT / "progress.json", status)
            if index <= 54 or index % 90 == 0:
                print(index, k, status["elapsed_s"], status["eta_min"], "min left", flush=True)
    print("Complete", stamp(), flush=True)


if __name__ == "__main__":
    with threadpoolctl.threadpool_limits(limits=1):
        main()
