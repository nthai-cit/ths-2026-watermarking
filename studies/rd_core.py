"""Post CTF-5 paired experiments. Run from the isolated study directory. All hooks are local to a worker."""

import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
from table18_setup import (
    CODE,
    Path,
    REF,
    ROOT,
    SEEDS,
    VERIFIED,
    aa,
    catalog,
    check,
    clock,
    contextlib,
    cv2,
    digest,
    inputs,
    io,
    json,
    load,
    manifest,
    np,
    pipe,
    prepare,
    save,
)
from table18_run import decode, apply
from study_inputs import ctf5
from datetime import datetime
import sys
import traceback

OUT = ROOT / "outputs" / "review_d_batch"
SUP = ROOT / "new_paper" / "supplementary"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def writecsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    save(tmp, rows)
    tmp.replace(path)


def writejson(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partjson")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf8")
    tmp.replace(path)


def start():
    env = check()
    assert aa.RANSAC_THRESHOLD == 3 and aa.MIN_FULL_INLIERS == 8 and pipe.adaptive_affine is aa
    cv2.setNumThreads(1)
    return env


def jobs():
    quality = {(r["image"], r["watermark"]): r for r in load(VERIFIED / "quality.csv")}
    return [(item, quality[item["image"], item["watermark"]]) for item in manifest()]


def refs(name, mark):
    return {
        (r["attack"], int(r["seed"])): r
        for r in load(REF / "runs" / ("new_" + name + "_" + mark + ".csv"))
    }


def scenarios(mode="all"):
    cli = dict(pipe.get_attack_scenarios())
    for meta, fn in catalog():
        a = meta["attack"]
        f = meta["family"]
        if mode == "geometry" and f not in ("rotate", "shear", "shear_extra"):
            continue
        if (
            mode == "texture"
            and f != "rotate"
            and a not in ("Original_No_Attack", "JPEG_Q80", "CenterCrop_20%")
        ):
            continue
        if meta["cli"]:
            fn = cli[a]
        for seed in SEEDS if meta["nseeds"] == 5 else [0]:
            yield a, f, seed, fn


def getmain(item, q):
    host, raw = inputs(item)
    wm = (raw > 127).astype(np.uint8)
    p = prepare(host, wm, False)
    alpha = int(q["alpha"])
    marked = p.render(alpha)
    assert len(p.positions) == int(q["nroi"]) and digest(marked.tobytes()) == q["marked_sha256"]
    return host, wm, p, alpha, marked


def metrics(b, wm):
    err = int(np.count_nonzero(wm != b))
    return dict(
        errors=err,
        ber=err * 100 / wm.size,
        nc=float(np.sum(wm * b) / (np.sqrt(float(wm.sum()) * float(b.sum())) + 1e-12)),
        hash=digest(b.tobytes()),
    )


def poolrun(name, worker, jobs_, count=12):
    count = min(count, int(os.environ.get("WM_WORKERS", "2")))
    import subprocess

    env = start()
    t = clock()
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    fpath = dest / "progress.log"

    def log(*args):
        s = " ".join(str(x) for x in (now(), round(clock() - t, 2), *args))
        print(s, flush=True)
        with fpath.open("a", encoding="utf8") as f:
            f.write(s + "\n")

    idx = os.environ.get("RD_SHARD")
    if idx is not None:
        failed = 0
        for i in range(int(idx), len(jobs_), count):
            try:
                log(i, worker(jobs_[i]))
            except Exception:
                failed += 1
                log("ERROR", i, traceback.format_exc())
                if failed >= 2:
                    break
        sys.exit(int(failed > 0))
    cfg = dict(
        environment=env,
        workers=count,
        started=now(),
        tasks=len(jobs_),
        script=sys.argv,
        hashes={f.name: digest(f.read_bytes()) for f in Path(__file__).parent.glob("rd_*.py")},
    )
    log("start", name, len(jobs_), count)
    writejson(dest / "launch.json", cfg)
    procs = []
    for i in range(count):
        with (dest / ("worker%02d.log" % i)).open("a", encoding="utf8") as stream:
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-B", "-u", *sys.argv],
                    env=dict(os.environ, RD_SHARD=str(i)),
                    stdout=stream,
                    stderr=stream,
                    stdin=subprocess.DEVNULL,
                )
            )
    failed = sum(proc.wait() != 0 for proc in procs)
    cfg.update(ended=now(), seconds=clock() - t, failed=failed)
    writejson(dest / "finish.json", cfg)
    log("end", failed)
    if failed:
        raise RuntimeError(str(failed) + " tasks failed")


def geometry(job):
    item, q = job
    name, mark = q["image"], q["watermark"]
    path = OUT / "geometry" / "pairs" / (name + "_" + mark + ".csv")
    if path.exists() and len(load(path)) == 130:
        return "saved " + path.stem
    host, wm, p, a, img = getmain(item, q)
    archive = refs(name, mark)
    rows = []
    # Reuse the image only, refit each model on the observed correspondences.
    for attack, fam, seed, op in scenarios("geometry"):
        y = apply(op, img, seed)
        base = archive[attack, seed]
        for thr in (3, 1, 5, 8, 10):
            aa.RANSAC_THRESHOLD = float(thr)
            try:
                b, z = decode(y, p, p.positions, a, wm.shape, [], False)
            finally:
                aa.RANSAC_THRESHOLD = 3.0
            z.pop("visible")
            z.pop("repeated")
            m = metrics(b, wm)
            if thr == 3:
                assert base["bits_sha256"] == m["hash"] and m["errors"] == int(base["errors"])
                matches = z["matches"]
            assert matches == z["matches"]
            rows.append(
                dict(
                    image=name,
                    watermark=mark,
                    alpha=a,
                    nroi=len(p.positions),
                    attack=attack,
                    family="rotate" if fam == "rotate" else "shear",
                    threshold=thr,
                    refs=len(p.safe_kp),
                    **z,
                    **m,
                )
            )
    assert len(rows) == 130, len(rows)
    writecsv(path, rows)
    return path.stem


if __name__ == "__main__":
    poolrun("geometry", geometry, jobs(), 12)

# Shared dependencies imported explicitly by the study workers.
__all__ = [
    "CODE",
    "Path",
    "ROOT",
    "apply",
    "clock",
    "contextlib",
    "ctf5",
    "cv2",
    "decode",
    "digest",
    "inputs",
    "io",
    "json",
    "load",
    "manifest",
    "np",
    "os",
    "pipe",
    "prepare",
    "sys",
]
