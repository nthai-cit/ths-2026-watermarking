"""Paired decoder experiment on fixed configuration D images. Run from the isolated study directory."""

import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
from study_inputs import (
    CODE,
    ROOT,
    cv2,
    np,
    manifest,
    inputs,
    digest,
    ProcessPoolExecutor,
    json,
    clock,
    contextlib,
    io,
    csv,
    pipe,
    adaptive_affine as aa,
    catalog,
    SEEDS,
    as_completed,
    Path,
    REF,
    load,
    save,
    OUT as VERIFIED,
)

OUT = ROOT / "outputs" / "registration_ablation"
BASE = aa.candidates
REGISTER = pipe._registration_candidates
RECEIVE = pipe._received_coefficients


def matkey(m):
    return None if m is None else m.tobytes()


def decode(img, des, kp, alpha, pos, shape):
    # Use original D for the first pass. Capture the matches and reuse coefficient
    # arrays for identical warps. Experiment hooks are local to one worker.
    info = dict(
        matches=0, p_ok=0, f_ok=0, auto_full=0, ambiguous=0, q_primary="", q_full="", switched=0
    )
    cache = {}
    models = dict(P=None, F=None, A=None)

    def record(src, dst):
        primary, other = BASE(src, dst)
        info["matches"] = len(src)
        if len(src) >= aa.MIN_AFFINE_INLIERS:
            for label, est in [("P", cv2.estimateAffinePartial2D), ("F", cv2.estimateAffine2D)]:
                fit = aa.Fit(
                    *est(src, dst, method=cv2.RANSAC, ransacReprojThreshold=aa.RANSAC_THRESHOLD)
                )
                if not aa.valid_affine_alignment(*fit, src, dst):
                    continue
                if label == "F":
                    a = fit.matrix[:, :2]
                    if (
                        np.linalg.det(a) <= 0
                        or np.linalg.svd(a, compute_uv=False)[1] <= aa.AFFINE_SCALE_EPS
                    ):
                        continue
                models[label] = aa.refine(src, dst, fit, label == "F")
                info[label.lower() + "_ok"] = 1
        models["A"] = primary
        info["auto_full"] = int(matkey(primary) != matkey(models["P"]))
        if info["auto_full"]:
            assert matkey(primary) == matkey(models["F"]) and other is None
        if other is not None:
            assert matkey(other) == matkey(models["F"])
            info["ambiguous"] = 1
        return primary, other

    def receive(x, m, *args):
        key = matkey(m)
        if key not in cache:
            cache[key] = RECEIVE(x, m, *args)
        return cache[key]

    def extract():
        return pipe.extract_watermark(
            img, des, kp, alpha, pos, shape, 42, use_affine_correction=True
        )

    try:
        aa.candidates = record
        pipe._received_coefficients = receive
        bits = {"D": extract()}
        if info["ambiguous"]:
            q0, q1 = (pipe._qim_confidence(cache[matkey(models[k])], alpha) for k in ("A", "F"))
            info.update(q_primary=q0, q_full=q1, switched=int(q1 > q0))
        decoded = {}
        for label, m in models.items():
            key = matkey(m)
            if key not in decoded:
                pipe._registration_candidates = lambda *a: (m, None)
                decoded[key] = extract()
            bits[label] = decoded[key]
        assert np.array_equal(bits["D"], bits["F" if info["switched"] else "A"])
        assert np.array_equal(bits["A"], bits["F" if info["auto_full"] else "P"])
        return info, bits
    finally:
        aa.candidates = BASE
        pipe._registration_candidates = REGISTER
        pipe._received_coefficients = RECEIVE


def run(job):
    item, q = job
    cv2.setNumThreads(1)
    name, mark = item["image"], item["watermark"]
    stem = "new_" + name + "_" + mark + ".csv"
    path = OUT / "runs" / stem
    ref = {(r["attack"], int(r["seed"])): r for r in load(REF / "runs" / stem)}
    host, raw = inputs(item)
    wm = (raw > 127).astype(np.uint8)
    a = int(q["alpha"])
    with contextlib.redirect_stdout(io.StringIO()):
        marked, _, pos, des, kp = pipe.embed_watermark(host, wm, a, 12, 42)
    sha = digest(marked.tobytes())
    assert sha == q["marked_sha256"] and len(pos) == int(q["nroi"]) and len(ref) == 288
    cli = dict(pipe.get_attack_scenarios())
    rows = []
    for meta, fn in catalog():
        attack = meta["attack"]
        if meta["cli"]:
            fn = cli[attack]
        for seed in SEEDS if meta["nseeds"] == 5 else [0]:
            if seed:
                np.random.seed(seed)
            x = fn(marked)
            expected = ref[attack, seed]
            assert int(expected["alpha"]) == a and expected["marked"] == sha
            info, results = decode(x, des, kp, a, pos, wm.shape)
            r = dict(image=name, watermark=mark, alpha=a, **meta, seed=seed, **info)
            for label, b in results.items():
                errors = int(np.count_nonzero(wm != b))
                nc = float(np.sum(wm * b) / (np.sqrt(float(wm.sum()) * float(b.sum())) + 1e-12))
                r[label + "_errors"] = errors
                r[label + "_nc"] = nc
                r[label + "_hash"] = digest(b.tobytes())
            assert (
                r["D_hash"] == expected["bits_sha256"]
                and r["D_errors"] == int(expected["errors"])
                and r["D_nc"] == float(expected["nc"])
            ), (name, mark, attack, seed)
            rows.append(r)
    assert len(rows) == 288 and sha == digest(marked.tobytes())
    save(path, rows)
    return stem, len(rows), sum(r["ambiguous"] for r in rows), sum(r["switched"] for r in rows)


if __name__ == "__main__":
    start = clock()
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    env = json.loads((VERIFIED / "environment.json").read_text())
    for f, h in env["sha256"].items():
        assert digest((ROOT / f).read_bytes()) == h, f
    assert cv2.__version__ == env["opencv"] and np.__version__ == env["numpy"]
    quality = {(r["image"], r["watermark"]): r for r in load(VERIFIED / "quality.csv")}
    jobs = [(i, quality[i["image"], i["watermark"]]) for i in manifest()]
    assert len(jobs) == len(quality) == 60
    workers = min(12, int(os.environ.get("WM_WORKERS", "2")))
    print("start", len(jobs), "pairs", workers, "workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        fs = [pool.submit(run, j) for j in jobs]
        for idx, f in enumerate(as_completed(fs), 1):
            print(idx, f.result(), round(clock() - start, 2), flush=True)
    env.update(
        seconds=clock() - start,
        workers=workers,
        experiment_sha=digest(Path(__file__).read_bytes()),
    )
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))
    print("all verified", flush=True)

# Shared dependencies imported explicitly by the study workers.
__all__ = [
    "CODE",
    "Path",
    "ProcessPoolExecutor",
    "REF",
    "ROOT",
    "SEEDS",
    "VERIFIED",
    "aa",
    "as_completed",
    "catalog",
    "clock",
    "contextlib",
    "csv",
    "cv2",
    "digest",
    "inputs",
    "io",
    "json",
    "load",
    "manifest",
    "np",
    "pipe",
    "save",
]
