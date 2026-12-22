"""Fixed-PSNR sensitivity on the common 20 hosts of Figure 16, using the common record saved for each host."""

from rd_shared90 import (
    FULL,
    PILOT,
    PRE,
    Path,
    RES,
    ROOT,
    S,
    attacks,
    bgr,
    cv2,
    decode_shared,
    digest,
    jobs,
    json,
    load,
    np,
    pipe,
    read_input,
    same_geometry,
    sha,
    sys,
    time,
    writecsv,
    writejson,
)
import rd_core

T = S.parent / "targets"


def target(task):
    d, h, mode = task
    n, logo_id, g = d["image"], d["logo"], d["group"]
    trial = mode == "pilot"
    p = T / mode / g / (n + "_" + logo_id)
    p.mkdir(parents=True, exist_ok=True)
    script = sha(Path(__file__).read_bytes())
    if (p / "record.json").exists():
        assert json.loads((p / "record.json").read_text())["script"] == script
        return g, n, logo_id, "cached"
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    t0 = time.monotonic()
    y, w = read_input(n, logo_id, 1024)
    goal = int(g[1:])
    assert max(abs(d["psnr"] - h["psnr"]), abs(d["psnr"] - goal), abs(h["psnr"] - goal)) <= 0.2
    baseline = S / "full" / (n + "_" + logo_id)
    record = json.loads((baseline / "record.json").read_text())
    assert record["script"] == sha((ROOT / "experiments/rd_shared90.py").read_bytes())
    rec = np.load(baseline / "geometry.npz")
    assert sha(b"".join(rec[k].tobytes() for k in ["xy", "centers", "des"])) == record["refid"]

    def points(array):
        return [cv2.KeyPoint(float(x), float(y), 1) for x, y in array]

    common = (points(rec["xy"]), rec["des"], points(rec["centers"]))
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
            if trial and attack not in PILOT:
                continue
            hv = digest(v)
            assert hashes[i].decode() == hv
            if hv not in cache:
                im, primary, alt = same_geometry(v, common)
                bits = decode_shared(job, common, v, im, trial or i in (0, 39, 101, 199, 285))
                cache[hv] = np.packbits(bits), int(primary is not None), int(alt is not None)
                if kind == "D" and (trial or i in (0, 39, 101, 199, 285)):
                    orig = pipe.extract_watermark(
                        bgr(v), common[1], common[0], d["alpha"], common[2], (32, 32), 42
                    )
                    assert np.array_equal(np.packbits(orig), prev[i])
            packed, applied, second = cache[hv]
            if kind == "D" and not second:
                assert np.array_equal(packed, prev[i])
            pack.append(packed)
            e = int((np.unpackbits(packed) != w.ravel()).sum())
            rows.append(
                dict(
                    group=g,
                    image=n,
                    logo=logo_id,
                    refid=record["refid"],
                    method=kind,
                    alpha=job["alpha"],
                    psnr=job["psnr"],
                    attack=attack,
                    seed=seed,
                    primary=applied,
                    alternative=second,
                    received=hv,
                    errors=e,
                )
            )
        assert len(pack) == (10 if trial else 288)
        np.savez_compressed(p / (kind + ".npz"), bits=pack)
    writecsv(p / "metrics.csv", rows)
    writejson(
        p / "record.json",
        dict(
            image=n,
            logo=logo_id,
            group=g,
            refid=record["refid"],
            script=script,
            seconds=time.monotonic() - t0,
            rows=len(rows),
        ),
    )
    return g, n, logo_id, len(rows), round(time.monotonic() - t0, 1)


def fixed_names():
    elig = load(FULL / "matching.csv")
    return sorted(
        set.intersection(
            *[
                {r["image"] for r in elig if r["protocol"] == g and r["host_pass"] == "True"}
                for g in ["C38", "C40", "C42"]
            ]
        )
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("pilot", "full")
    ns = fixed_names()
    assert len(ns) == 20
    pool = {
        (r["group"], r["image"], r["logo"], r["method"]): r
        for r in jobs()
        if r["bits"] == 1024 and r["method"] != "ReDMark"
    }
    tasks = [
        (pool[g, n, logo_id, "D"], pool[g, n, logo_id, "Hamidi"], mode)
        for g in ["C38", "C40", "C42"]
        for n in ns
        for logo_id in ("cict", "ctu")
        if mode == "full" or n in ["4.2.05", "4.2.07"]
    ]
    if mode == "full":
        assert len(tasks) == 120
        for g in ("C38", "C40", "C42"):
            for n in ["4.2.05", "4.2.07"]:
                for logo_id in ["cict", "ctu"]:
                    assert json.loads(
                        (T / "pilot" / g / (n + "_" + logo_id) / "record.json").read_text()
                    )["script"] == sha(Path(__file__).read_bytes())
    rd_core.OUT = T
    rd_core.poolrun(mode, target, tasks, 12 if mode == "full" else 6)
