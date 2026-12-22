"""Common reference and primary registration control for Table 25, group A only."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
from table15_evaluate import (
    FULL,
    PRE,
    Path,
    RES,
    ROOT,
    Watermarker,
    apply_dwt,
    attacks,
    bgr,
    contextlib,
    cv2,
    dct,
    digest,
    gray,
    gray_checked,
    io,
    jobs,
    json,
    load,
    np,
    pipe,
    read_input,
    sha,
    sys,
)
from rd_core import writecsv, writejson
import time

S = ROOT / "outputs/review_after_ctf5/revision90/shared"
PILOT = [
    "Original_No_Attack",
    "Rotate_30deg",
    "JPEG_Q80",
    "SaltPepper_0.05",
    "CenterCrop_20%",
    "Shear_x_0.1",
]


def same_geometry(v, common):
    kp, des, centers = common
    im = bgr(v)
    primary, alternate = pipe._registration_candidates(im, des, kp, 46, 0)
    if primary is not None:
        im = cv2.warpAffine(
            im,
            cv2.invertAffineTransform(primary),
            (512, 512),
            flags=cv2.INTER_LANCZOS4,
            borderValue=(255, 255, 255),
        )
    return im, primary, alternate


def decode_shared(job, common, v, primary_img, check):
    kp, des, centers = common
    if job["method"] == "D":
        return pipe.extract_watermark(
            primary_img,
            des,
            kp,
            job["alpha"],
            centers,
            (32, 32),
            42,
            use_affine_correction=False,
        )
    ham = Watermarker(alpha=job["alpha"])
    ij = np.array(ham.mid_band_idx).T
    p0, p1 = ham._generate_pn_sequences(123, len(ham.mid_band_idx))
    corrected = gray(primary_img).astype(np.float32)
    hl = apply_dwt(corrected)[1]
    blocks = hl.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(1024, 8, 8)
    c = dct(dct(blocks, axis=1, norm="ortho"), axis=2, norm="ortho")[:, ij[0], ij[1]].T.copy().T
    bits = ((c * p1).mean(axis=1) > (c * p0).mean(axis=1)).reshape(32, 32)
    if check:
        assert np.array_equal(bits, ham.extract(corrected, 123, (32, 32)) > 127)
    return bits


def runone(t):
    pair, mode = t
    d, h = pair
    n, logo_id = d["image"], d["logo"]
    pilot = mode == "pilot"
    p = S / mode / (n + "_" + logo_id)
    p.mkdir(parents=True, exist_ok=True)
    script = sha(Path(__file__).read_bytes())
    if (p / "record.json").exists():
        assert json.loads((p / "record.json").read_text())["script"] == script
        return n, logo_id, "cached"
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    t0 = time.monotonic()
    y, w = read_input(n, logo_id, 1024)
    assert abs(d["psnr"] - h["psnr"]) < 0.060
    with contextlib.redirect_stdout(io.StringIO()):
        plan = pipe.prepare_embedding(bgr(y), w, 12, 42, 0)
    assert pipe._roi_layout(1024)[1] == 92 and len(plan.positions) == d["copies"]
    assert digest(gray_checked(plan.render(d["alpha"]))) == d["marked_sha256"]
    arrays = [
        np.array([x.pt for x in z], dtype="<f4") for z in (plan.safe_kp, plan.positions)
    ] + [np.asarray(plan.safe_des, dtype="<f4")]
    np.savez_compressed(p / "geometry.npz", xy=arrays[0], centers=arrays[1], des=arrays[2])
    rec = np.load(p / "geometry.npz")

    def points(array):
        return [cv2.KeyPoint(float(x), float(y), 1) for x, y in array]

    common = (points(rec["xy"]), rec["des"], points(rec["centers"]))
    refid = sha(b"".join(x.tobytes() for x in arrays))
    meta = dict(
        image=n,
        logo=logo_id,
        refid=refid,
        reference_bytes=sum(x.nbytes for x in arrays),
        sift=len(common[0]),
        nroi=len(common[2]),
        script=script,
    )
    rows = []
    for job in [d, h]:
        kind = job["method"]
        assert job["source_sha256"] == digest(y) and job["watermark_sha256"] == digest(w)
        marked = cv2.imread(str(PRE / (job["job"] + ".png")), 0)
        archive = np.load(RES / (job["job"] + ".npz"))
        assert (
            digest(marked) == job["marked_sha256"]
            and abs(cv2.PSNR(y, marked) - job["psnr"]) < 1e-8
        )
        prev = archive["bits"]
        hashes = archive["hashes"]
        assert prev.shape == (288, 128)
        pack = []
        cache = {}
        for i, (attack, seed, v) in enumerate(attacks(marked)):
            if pilot and attack not in PILOT:
                continue
            hv = digest(v)
            assert hashes[i].decode() == hv
            if hv not in cache:
                im, primary, alt = same_geometry(v, common)
                bits = decode_shared(job, common, v, im, pilot or i in (0, 39, 101, 199, 285))
                cache[hv] = np.packbits(bits), int(primary is not None), int(alt is not None)
                if kind == "D" and (pilot or i in (0, 39, 101, 199, 285)):
                    orig = pipe.extract_watermark(
                        bgr(v), common[1], common[0], d["alpha"], common[2], (32, 32), 42
                    )
                    assert np.array_equal(np.packbits(orig), prev[i])
            packed, applied, second = cache[hv]
            if kind == "D" and not second:
                assert np.array_equal(packed, prev[i])
            pack.append(packed)
            e = int((np.unpackbits(packed) != w.ravel()).sum())
            before = int((np.unpackbits(prev[i]) != w.ravel()).sum())
            rows.append(
                dict(
                    image=n,
                    logo=logo_id,
                    refid=refid,
                    method=kind,
                    alpha=job["alpha"],
                    psnr=job["psnr"],
                    attack=attack,
                    seed=seed,
                    primary=applied,
                    alternative=second,
                    received=hv,
                    errors=e,
                    original_errors=before,
                )
            )
        assert len(pack) == (10 if pilot else 288)
        np.savez_compressed(p / (kind + ".npz"), bits=pack)
    writecsv(p / "metrics.csv", rows)
    writejson(p / "record.json", dict(**meta, seconds=time.monotonic() - t0, rows=len(rows)))
    return n, logo_id, len(rows), round(time.monotonic() - t0, 2)


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("pilot", "full")
    pool = {
        (r["image"], r["logo"], r["method"]): r
        for r in jobs()
        if r["group"] == "A" and r["method"] != "ReDMark"
    }
    assert len(pool) == 120
    todo = [
        ([pool[n, logo_id, k] for k in ["D", "Hamidi"]], mode)
        for n, logo_id, k in pool
        if k == "D" and (mode == "full" or n in ["4.2.05", "4.2.07"])
    ]
    if mode == "full":
        assert all(
            json.loads((S / "pilot" / (n + "_" + logo_id) / "record.json").read_text())[
                "script"
            ]
            == sha(Path(__file__).read_bytes())
            for n in ["4.2.05", "4.2.07"]
            for logo_id in ["cict", "ctu"]
        )
    import rd_core

    rd_core.OUT = S
    rd_core.poolrun(mode, runone, todo, 4 if mode == "pilot" else 12)

# Shared dependencies imported explicitly by the study workers.
__all__ = [
    "FULL",
    "PRE",
    "Path",
    "RES",
    "ROOT",
    "attacks",
    "bgr",
    "cv2",
    "digest",
    "jobs",
    "json",
    "load",
    "np",
    "pipe",
    "read_input",
    "sha",
    "sys",
    "time",
    "writecsv",
    "writejson",
]
