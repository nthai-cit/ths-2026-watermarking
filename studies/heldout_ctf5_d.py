"""Evaluate the frozen D embedding surface on the eight reserved processing settings."""

import os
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
    contextlib,
    io,
    json,
    Path,
    clock,
    csv,
    read,
    ProcessPoolExecutor,
    platform,
)
from models import watermark_pipeline as pipe
from concurrent.futures import as_completed
from collections import Counter

BASE = ROOT / "outputs/ctf5_phase2"
OUT = BASE / "heldout"
FILES = OUT / "pairs"
FROZEN = BASE / "replay/frozen_choices.csv"
PROTOCOL = BASE / "protocol.json"
CONFIG = json.loads(PROTOCOL.read_text())


def sha(path):
    return digest(path.read_bytes())


def key(r):
    return r["image"], r["watermark"]


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def store(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8"
    )
    tmp.replace(path)


def attacks(img):
    border = cv2.BORDER_REFLECT_101
    for f in CONFIG["evaluation"]["families"]:
        family = f["type"]
        if family == "webp":
            for q in f["quality"]:
                ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, q])
                assert ok and buf[:4].tobytes() == b"RIFF" and buf[8:12].tobytes() == b"WEBP"
                yield family, q, cv2.imdecode(buf, cv2.IMREAD_COLOR)
        elif family == "motion_blur":
            for width in f["width"]:
                kernel = np.ones((1, width), dtype=np.float64) / width
                yield family, width, cv2.filter2D(img, -1, kernel, borderType=border)
        elif family == "posterize":
            x = img.astype(np.float64)
            for L in f["levels"]:
                yield (
                    family,
                    L,
                    np.rint(np.rint(x * (L - 1) / 255) * 255 / (L - 1)).astype(np.uint8),
                )
        elif family == "bilateral":
            for sc in f["sigmaColor"]:
                yield (
                    family,
                    sc,
                    cv2.bilateralFilter(
                        img, f["diameter"], sc, f["sigmaSpace"], borderType=border
                    ),
                )
        else:
            raise ValueError(family)


def sanity():
    test = np.random.default_rng(57).integers(0, 256, (40, 64, 3), dtype="uint8")
    test[:4] = np.repeat(np.arange(256, dtype=np.uint8).reshape(4, 64, 1), 3, axis=2)
    orig = test.copy()
    results = {}
    for f, a, y in attacks(test):
        assert y.shape == test.shape and y.dtype == test.dtype and not np.array_equal(y, test)
        if f == "motion_blur":
            z = np.pad(test.astype(float), ((0, 0), (a // 2, a // 2), (0, 0)), mode="reflect")
            assert np.array_equal(y, np.rint(sum(z[:, i : i + 64] for i in range(a)) / a))
        if f == "posterize":
            assert len(np.unique(y)) == a and np.all(y[0, 0] == 0) and np.all(y[3, -1] == 255)
        results[f + "_" + str(a)] = digest(y.tobytes())
    assert np.array_equal(test, orig) and len(set(results.values())) == 8
    return results


def one(arg):
    item, ref, sig = arg
    host, raw = inputs(item)
    k = key(item)
    path = FILES / ("_".join(k) + ".json")
    if path.exists():
        data = json.loads(path.read_text())
        if data["signature"] == sig and len(data["rows"]) == 288:
            return k, True
    padded, (h, w) = pipe.pad_watermark(raw, color=255)
    wm = (padded > 127).astype(np.uint8)
    assert (h, w) == wm.shape == (64, 64)
    rows = []
    with contextlib.redirect_stdout(io.StringIO()):
        plan = pipe.prepare_embedding(host, wm, 12, 42, inner_ratio=0)
        for a in range(85, 121):
            marked = plan.render(a)
            mh = digest(marked.tobytes())
            assert mh == ref[a]["marked_sha256"] and len(plan.positions) == int(ref[a]["nroi"])
            for family, level, y in attacks(marked):
                assert y.shape == marked.shape and y.dtype == np.uint8
                yh = digest(y.tobytes())
                bits = pipe.extract_watermark(
                    y,
                    plan.safe_des,
                    plan.safe_kp,
                    a,
                    plan.positions,
                    wm.shape,
                    42,
                    use_affine_correction=True,
                    inner_ratio=0,
                )[:h, :w]
                assert bits.shape == wm.shape and np.all((bits == 0) | (bits == 1))
                err = int(np.count_nonzero(bits != wm))
                norm = float(np.sqrt(float(wm.sum()) * float(bits.sum())))
                nc = float(np.sum(wm * bits) / (norm + 1e-12))
                rows.append(
                    dict(
                        image=k[0],
                        watermark=k[1],
                        alpha=a,
                        family=family,
                        level=level,
                        condition=family + "_" + str(level),
                        errors=err,
                        ber=err / 4096,
                        BER_pct=100 * err / 4096,
                        NC=nc,
                        unchanged=int(mh == yh),
                        zero_output=int(bits.sum() == 0),
                        marked_sha256=mh,
                        received_sha256=yh,
                        bits_sha256=digest(bits.tobytes()),
                    )
                )
            assert digest(marked.tobytes()) == mh
    assert len(rows) == 288
    store(path, dict(signature=sig, rows=rows))
    return k, False


def main():
    assert (
        __debug__
        and sha(PROTOCOL) == "9cb4cbf454ddb7369f39a78b80aa3f0ddf8344274d24117244e594bd3ee3d821"
    )
    assert sha(FROZEN) == "dfb9d2d91e3f3ef4b5dc0326a4288ebb5e5fdfacad9225c9ac14e94b6598f113"
    assert Path(pipe.__file__).resolve() == CODE / "models/watermark_pipeline.py"
    env = json.loads((BASE / "scan/environment.json").read_text())
    replay = json.loads((BASE / "replay/environment.json").read_text())
    assert env["protocol_sha256"] == sha(PROTOCOL) and replay["frozen_choices_sha256"] == sha(
        FROZEN
    )
    for path, h in env["source_sha256"].items():
        assert sha(ROOT / path) == h
    for path, h in replay["inputs"].items():
        assert sha(BASE / path) == h
    items = {key(r): r for r in manifest()}
    ref = {k: {} for k in items}
    for r in read(BASE / "scan/surface.csv"):
        ref[key(r)][int(r["alpha"])] = r
    assert len(ref) == 60 and all(len(s) == 36 for s in ref.values())
    frozen = read(FROZEN)
    assert len(frozen) == 12480
    for r in frozen:
        m = ref[key(r)][int(r["alpha"])]
        assert m["marked_sha256"] == r["marked_sha256"] and m["J"] == r["J_full"]
    meta = dict(
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        pywt=pywt.__version__,
        script=sha(Path(__file__)),
        inputs=replay["inputs"],
        source=env["source_sha256"],
        frozen=sha(FROZEN),
        test=sanity(),
        codec=[v.strip() for v in cv2.getBuildInformation().splitlines() if "WEBP" in v],
        workers=8,
        opencv_threads=cv2.getNumThreads(),
    )
    assert all(meta[n] == env[n] for n in ["opencv", "numpy", "scipy", "pywt", "python"])
    sig = digest(json.dumps(meta, sort_keys=True).encode())
    FILES.mkdir(exist_ok=True, parents=True)
    store(OUT / "precheck.json", dict(signature=sig, **meta))
    print("Passed synthetic and frozen input checks.", flush=True)
    started = clock()
    done = []
    reused = 0
    with ProcessPoolExecutor(min(8, int(os.environ.get("WM_WORKERS", "2")))) as pool:
        for f in as_completed([pool.submit(one, (items[k], ref[k], sig)) for k in sorted(ref)]):
            k, cached = f.result()
            done.append(k)
            reused += int(cached)
            if len(done) % 5 == 0:
                print(
                    len(done),
                    "pairs",
                    len(done) * 288,
                    "decodes",
                    round(clock() - started, 1),
                    "s",
                    flush=True,
                )
    allrows = []
    for k in sorted(done):
        d = json.loads((FILES / ("_".join(k) + ".json")).read_text())
        assert d["signature"] == sig
        allrows.extend(d["rows"])
    assert len(allrows) == len({(key(r), r["alpha"], r["condition"]) for r in allrows}) == 17280
    assert Counter(r["condition"] for r in allrows) == {c: 2160 for c in meta["test"]}
    write(OUT / "heldout.csv", allrows)
    store(
        OUT / "environment.json",
        dict(
            **meta,
            signature=sig,
            seconds=clock() - started,
            reused=reused,
            pairs=len(done),
            decodes=len(allrows),
            unchanged=sum(r["unchanged"] for r in allrows),
            zero_output=sum(r["zero_output"] for r in allrows),
            heldout_sha256=sha(OUT / "heldout.csv"),
        ),
    )
    print("Verified 17280 decodes", flush=True)


if __name__ == "__main__":
    main()
