"""Complete system comparison for Tables 23 and 24. Run prepare then evaluate. Individual jobs are resumable."""

import os
from table15_pilot import (
    CODE,
    Path,
    REF,
    ROOT,
    Red,
    SIFTEngine,
    Watermarker,
    apply_dwt,
    bgr,
    build_methods,
    calibrate,
    contextlib,
    cv2,
    digest,
    gray,
    gray_checked,
    io,
    json,
    load,
    np,
    pipe,
    pix,
    sha,
    structural_similarity,
    sys,
    time,
)
import table15_pilot as pilot
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback

FULL = ROOT / "outputs/table15_full"
PRE = FULL / "prepared"
RES = FULL / "runs"
for p in (PRE, RES):
    p.mkdir(parents=True, exist_ok=True)
hosts = load(REF / "host_inputs.csv")
paths = {r["image"]: ROOT / r["source_path"] for r in load(ROOT / "experiments/hosts.csv")}


def read_input(name, logo_id, bits):
    h = next(r for r in hosts if r["host"] == name)
    x, y = int(h["x0"]), int(h["y0"])
    path = paths[name]
    assert sha(path.read_bytes()) == h["source_sha256"]
    im = cv2.imread(str(path), 1)[y : y + 512, x : x + 512].copy()
    g = gray(im)
    assert digest(g) == h["gray512_sha256"]
    raw = cv2.imread(str(CODE / "data/watermark" / (logo_id + ".png")), 0)
    w = (
        (raw if bits == 4096 else cv2.resize(raw, (32, 32), interpolation=cv2.INTER_AREA)) > 127
    ).astype(np.uint8)
    assert digest(w) == next(
        r["bits_sha256"]
        for r in load(REF / "logo_inputs.csv")
        if r["watermark"] == logo_id and int(r["bits"]) == bits
    )
    return g, w


def tags():
    return [
        (h["host"], logo_id, b)
        for h in hosts
        for logo_id in ("cict", "ctu")
        for b in (1024, 4096)
    ]


def prepare(t):
    name, logo_id, b = t
    tag = f"{name}_{logo_id}_{b}"
    out = PRE / (tag + ".json")
    if out.exists():
        return tag
    pilot.OUT = PRE
    y, w = read_input(*t)
    methods = build_methods(Red(), y, w, tag)
    base = methods["D"]
    anchor = cv2.PSNR(y, base[0](base[2]))
    profiles = [("A" if b == 1024 else "B", anchor)]
    if b == 1024:
        profiles.extend([("C38", 38.0), ("C40", 40.0), ("C42", 42.0)])
    rows = []
    for method, (render, prep, default, bounds, count) in methods.items():
        for group, target in profiles:
            a, trace = (
                (default, [])
                if method == "D" and group in ("A", "B")
                else calibrate(render, y, target, *bounds)
            )
            im = render(a)
            ps = cv2.PSNR(y, im)
            job = f"{tag}_{method}_{group}"
            assert cv2.imwrite(str(PRE / (job + ".png")), im)
            rows.append(
                dict(
                    job=job,
                    image=name,
                    logo=logo_id,
                    bits=b,
                    method=method,
                    group=group,
                    alpha=a,
                    copies=count,
                    psnr=ps,
                    ssim=structural_similarity(y, im, data_range=255),
                    target=target,
                    gap=ps - target,
                    history=trace,
                    source_sha256=digest(y),
                    watermark_sha256=digest(w),
                    marked_sha256=digest(im),
                )
            )
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(out)
    return tag


def jobs():
    return [
        r
        for n, logo_id, b in tags()
        for r in json.loads((PRE / f"{n}_{logo_id}_{b}.json").read_text())
    ]


def execute(fn, tasks, n, mode):
    start = time.monotonic()
    fail = 0
    with (
        (FULL / (mode + ".log")).open("a") as log,
        ProcessPoolExecutor(min(n, int(os.environ.get("WM_WORKERS", "2")))) as pool,
    ):
        futures = {pool.submit(fn, t): t for t in tasks}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                result = f.result()
            except Exception:
                fail += 1
                result = str(futures[f])[:110] + " " + traceback.format_exc()
            line = f"{i}/{len(tasks)} {time.monotonic() - start:.1f}s fail={fail} {result}"
            print(line, file=log, flush=True)
            if i % 20 == 0 or i == len(tasks):
                print(line[:140], flush=True)
    assert fail == 0


if __name__ == "__main__" and sys.argv[1] == "prepare":
    execute(prepare, tags(), int(sys.argv[2]), "prepare")
    assert len(jobs()) == 840

# Shared dependencies imported explicitly by the study workers.
__all__ = [
    "Path",
    "ROOT",
    "Red",
    "SIFTEngine",
    "Watermarker",
    "apply_dwt",
    "bgr",
    "calibrate",
    "contextlib",
    "cv2",
    "digest",
    "gray",
    "gray_checked",
    "io",
    "json",
    "load",
    "np",
    "pipe",
    "pix",
    "sha",
    "structural_similarity",
    "sys",
]
