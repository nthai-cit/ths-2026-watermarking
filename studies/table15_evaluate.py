"""Run all 240 conditions. Only memoize bit decisions for byte-identical inputs of the same job."""

from table15_full import (
    FULL,
    PRE,
    Path,
    RES,
    ROOT,
    Red,
    SIFTEngine,
    Watermarker,
    apply_dwt,
    bgr,
    calibrate,
    contextlib,
    cv2,
    digest,
    execute,
    gray,
    gray_checked,
    io,
    jobs,
    json,
    load,
    np,
    pipe,
    pix,
    read_input,
    sha,
    structural_similarity,
    sys,
)
from scipy.fftpack import dct
from functools import lru_cache


@lru_cache(None)
def catalog_full():
    from study_attacks import catalog

    tests = list(catalog())
    expected = load(ROOT / "outputs/system_pair/catalog.csv")
    assert [{k: str(v) for k, v in m.items()} for m, _ in tests] == expected
    assert sum(m["nseeds"] for m, _ in tests) == 288
    return tests


def attacks(y):
    for m, fn in catalog_full():
        for s in range(1001, 1006) if m["nseeds"] == 5 else [0]:
            if s:
                np.random.seed(s)
            x = (
                bgr(y)
                if m["attack"]
                in (
                    "BrightnessAdjustment_1.5",
                    "HistogramEqualization_0.5",
                    "HistogramEqualization",
                )
                else y.copy()
            )
            out = gray_checked(fn(x))
            assert out.shape == y.shape and out.dtype == np.uint8
            yield m["attack"], s, out


@lru_cache(None)
def network():
    return Red()


def decoder(r, y, w, marked):
    a = r["alpha"]
    if r["method"] == "D":
        plan = pipe.prepare_embedding(bgr(y), w, 12, 42, 0)
        assert len(plan.positions) == r["copies"]
        assert digest(gray_checked(plan.render(a))) == r["marked_sha256"]

        def decode(v, i):
            return pipe.extract_watermark(
                bgr(v), plan.safe_des, plan.safe_kp, a, plan.positions, w.shape, 42
            )

        return decode, len(plan.safe_kp), len(plan.positions)
    if r["method"] == "ReDMark":
        red = network()
        return (lambda v, i: red.decode(v, w.shape)), 0, 0
    assert w.size == 1024
    ham = Watermarker(alpha=a)
    z = ham.embed(y.astype(np.float32), w * 255, key=123)
    assert digest(pix(z)) == r["marked_sha256"]
    engine = SIFTEngine()
    kp, des = engine.get_features(z)
    assert len(kp) > 4
    ij = np.array(ham.mid_band_idx).T
    p0, p1 = ham._generate_pn_sequences(123, len(ham.mid_band_idx))

    def decode(v, i):
        corrected = engine.correct_geometric_attacks(v.astype(np.float32), kp, des)
        # Same row-major blocks, orthonormal column then row DCT, dot product with each PN.
        hl = apply_dwt(corrected)[1]
        blocks = hl.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(1024, 8, 8)
        c = (
            dct(dct(blocks, axis=1, norm="ortho"), axis=2, norm="ortho")[:, ij[0], ij[1]]
            .T.copy()
            .T
        )
        bits = ((c * p1).mean(axis=1) > (c * p0).mean(axis=1)).reshape(w.shape)
        if i in (0, 39, 101, 199, 285):
            assert np.array_equal(bits, ham.extract(corrected, 123, w.shape) > 127)
        return bits

    return decode, len(kp), 0


def run(r):
    dest = RES / (r["job"] + ".npz")
    if dest.exists():
        return r["job"] + " cached"
    cv2.setRNGSeed(42)
    y, w = read_input(r["image"], r["logo"], r["bits"])
    marked = cv2.imread(str(PRE / (r["job"] + ".png")), 0)
    assert digest(marked) == r["marked_sha256"]
    cache = {}
    decisions = []
    hashes = []
    with contextlib.redirect_stdout(io.StringIO()):
        dec, nkp, nroi = decoder(r, y, w, marked)
        for i, (attack, seed, v) in enumerate(attacks(marked)):
            h = digest(v)
            if h not in cache:
                bits = dec(v, i)
                assert bits.shape == w.shape and np.isin(bits, [0, 1]).all() and digest(v) == h
                cache[h] = np.packbits(bits.astype(np.uint8))
            decisions.append(cache[h])
            hashes.append(h)
        assert len(decisions) == 288
    assert digest(marked) == r["marked_sha256"]
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        hashes=np.array(hashes, "S64"),
        bits=np.stack(decisions),
        nkp=nkp,
        nroi=nroi,
        marked=digest(marked),
    )
    tmp.replace(dest)
    return r["job"] + " n=" + str(len(cache))


if __name__ == "__main__":
    catalog_full()
    tasks = jobs()
    assert len(tasks) == 840
    # Finish A, B first. Distribute the more feature-rich hosts across workers.
    tasks.sort(key=lambda r: (r["group"], r["image"], r["logo"]))
    todo = [r for r in tasks if not (RES / (r["job"] + ".npz")).exists()]
    execute(run, todo, int(sys.argv[1]), "evaluate")

# Shared dependencies imported explicitly by the study workers.
__all__ = [
    "FULL",
    "PRE",
    "Path",
    "RES",
    "ROOT",
    "Watermarker",
    "apply_dwt",
    "bgr",
    "calibrate",
    "contextlib",
    "cv2",
    "dct",
    "digest",
    "execute",
    "gray",
    "gray_checked",
    "io",
    "jobs",
    "json",
    "load",
    "np",
    "pipe",
    "pix",
    "read_input",
    "sha",
    "structural_similarity",
    "sys",
]
