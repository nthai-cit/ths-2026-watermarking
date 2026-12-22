"""Table 29. Fixed alpha and seed, same sample for each paired decoder."""

import os
from table18_setup import (
    OUT,
    Path,
    ProcessPoolExecutor,
    REF,
    SEEDS,
    VERIFIED,
    aa,
    as_completed,
    catalog,
    check,
    clock,
    cv2,
    detector,
    digest,
    inputs,
    json,
    load,
    manifest,
    np,
    pipe,
    prepare,
    save,
)
import sys
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import maximum_bipartite_matching

SAVED_FILTER = pipe.filter_keypoints_in_annulus
SAVED_FIT = aa.candidates
SAVED_REFINE = aa.refine
SAVED_CONF = pipe._qim_confidence


def coords(kp):
    return np.unique(np.asarray([p.pt for p in kp], dtype=float).reshape(-1, 2), axis=0)


def visible(ref, attack, h, w):
    # Map reference points through the known attack, only for diagnostics.
    p = ref.copy()
    if attack.startswith("Shear_"):
        _, ax, v, *_ = attack.split("_")
        if ax == "x":
            p[:, 0] += float(v) * (p[:, 1] - h / 2)
        else:
            p[:, 1] += float(v) * (p[:, 0] - w / 2)
    if attack.startswith(("Rotate_", "rotate5_", "Zoom_")) or attack.endswith("_rotate5"):
        angle = float(attack.split("_")[1][:-3]) if attack.startswith("Rotate_") else 5
        zoom = attack.startswith("Zoom_")
        M = cv2.getRotationMatrix2D(
            (w / 2, h / 2), 0 if zoom else angle, float(attack[5:]) / 100 if zoom else 1
        )
        p = p @ M[:, :2].T + M[:, 2]
    # Scaling resizes back to the original canvas; it has no net coordinate change.
    if "Crop" in attack or attack.startswith("center20_"):
        pct = 20 if attack.startswith("center20_") else int(attack.split("_")[1][:-1])
        side = int(np.sqrt(pct / 100) * h)
        x, y = (0, 0) if attack.startswith("Corner") else ((w - side) // 2, (h - side) // 2)
        p = p[~((p[:, 0] >= x) & (p[:, 0] < x + side) & (p[:, 1] >= y) & (p[:, 1] < y + side))]
    r2 = ((p - [w / 2, h / 2]) ** 2).sum(axis=1)
    return p[(r2 > 0) & (r2 < (min(w, h) / 2 - 102) ** 2)]


def repeat(ref, kp):
    if not len(ref) or not len(kp):
        return 0
    g = (
        cKDTree(ref)
        .sparse_distance_matrix(cKDTree(coords(kp)), 3.0, output_type="coo_matrix")
        .tocsr()
    )
    return int((maximum_bipartite_matching(g, perm_type="column") >= 0).sum())


def decode(img, plan, positions, alpha, shape, ref, orb_mode):
    stats = dict(
        kp=0, visible=len(ref), repeated=0, matches=0, inliers=0, choice="identity", qim=0
    )
    fits = {}
    scores = []

    def filt(*args):
        kp, des = SAVED_FILTER(*args)
        stats.update(kp=len(kp), repeated=repeat(ref, kp))
        return kp, des

    def refine(src, dst, fit, full):
        mat = SAVED_REFINE(src, dst, fit, full)
        if mat is not None:
            fits[id(mat)] = ("full" if full else "partial", int(fit.mask.sum()))
        return mat

    matrices = []

    def choose(s, d):
        stats["matches"] = len(s)
        pair = SAVED_FIT(s, d)
        matrices.extend(pair)
        return pair

    def confidence(x, a):
        v = SAVED_CONF(x, a)
        scores.append(v)
        return v

    try:
        aa.refine = refine
        aa.candidates = choose
        pipe.filter_keypoints_in_annulus = filt
        pipe._qim_confidence = confidence
        with detector(orb_mode):
            bits = pipe.extract_watermark(
                img, plan.safe_des, plan.safe_kp, alpha, positions, shape, 42
            )
        if matrices:
            assert len(scores) == (2 if matrices[1] is not None else 0)
            # Main code calls confidence(alternative) before confidence(primary).
            changed = bool(scores and scores[0] > scores[1])
            m = matrices[int(changed)]
            stats["qim"] = int(bool(scores))
            if m is not None:
                stats["choice"], stats["inliers"] = fits[id(m)]
        return bits, stats
    finally:
        pipe.filter_keypoints_in_annulus = SAVED_FILTER
        aa.candidates = SAVED_FIT
        aa.refine = SAVED_REFINE
        pipe._qim_confidence = SAVED_CONF


def metric(row, k, b, wm):
    row[k + "_errors"] = int(np.count_nonzero(wm != b))
    row[k + "_nc"] = float(np.sum(wm * b) / (np.sqrt(float(wm.sum()) * float(b.sum())) + 1e-12))
    row[k + "_hash"] = digest(b.tobytes())


def apply(fn, img, seed):
    if seed:
        np.random.seed(seed)
    return fn(img)


def run(job):
    item, q, mode = job
    cv2.setNumThreads(1)
    host, raw = inputs(item)
    shape = host.shape[:2]
    wm = (raw > 127).astype(np.uint8)
    assert wm.shape == (64, 64)
    a = int(q["alpha"])
    name, mark = item["image"], item["watermark"]
    stem = "new_" + name + "_" + mark + ".csv"
    ref = {(r["attack"], int(r["seed"])): r for r in load(REF / "runs" / stem)}
    s, o = [prepare(host, wm, v) for v in (False, True)]
    assert len(s.positions) == int(q["nroi"]) and len(o.positions)
    if mode == "matched":
        n = min(len(s.positions), len(o.positions))
        for plan in (s, o):
            del plan.regions[n:]
            del plan.positions[n:]
    sm, om = s.render(a), o.render(a)
    info = dict(image=name, watermark=mark, alpha=a)
    for k, plan, img in [("S", s, sm), ("O", o, om)]:
        info.update(
            {
                k + "_n": len(plan.positions),
                k + "_refs": len(plan.safe_kp),
                k + "_coords": str([p.pt for p in plan.positions]),
                k + "_marked": digest(img.tobytes()),
                k + "_psnr": cv2.PSNR(host, img),
                k + "_ssim": pipe.ssim_func(host, img, channel_axis=2),
            }
        )
    if mode != "matched":
        assert info["S_marked"] == q["marked_sha256"] and float(q["psnr"]) == info["S_psnr"]
    cli = dict(pipe.get_attack_scenarios())
    refs = [coords(p.safe_kp) for p in (s, o)]
    result = []
    for meta, fn in catalog():
        attack = meta["attack"]
        if mode == "pilot" and attack not in [
            "Original_No_Attack",
            "SaltPepper_0.05",
            "JPEG_Q80",
            "Rotate_30deg",
            "CenterCrop_20%",
            "Shear_x_0.1_scale09",
        ]:
            continue
        if meta["cli"]:
            fn = cli[attack]
        ps, po = [visible(z, attack, *shape) for z in refs]
        for seed in SEEDS if meta["nseeds"] == 5 else [0]:
            x = apply(fn, sm, seed)
            y = apply(fn, om, seed)
            row = dict(image=name, watermark=mark, alpha=a, **meta, seed=seed)
            for k, img, plan, pos, pts in [
                ("S", x, s, s.positions, ps),
                ("O", y, o, o.positions, po),
                ("M", x, o, s.positions, po),
            ]:
                if k == "M" and mode == "matched":
                    continue
                bits, z = decode(img, plan, pos, a, wm.shape, pts, k != "S")
                metric(row, k, bits, wm)
                row.update({k + "_" + key: v for key, v in z.items()})
                if mode == "pilot" and k == "O":
                    with detector(True):
                        assert np.array_equal(
                            bits,
                            pipe.extract_watermark(
                                y, o.safe_des, o.safe_kp, a, o.positions, wm.shape, 42
                            ),
                        )
            if mode != "matched":
                b = pipe.extract_watermark(
                    x,
                    s.safe_des,
                    s.safe_kp,
                    a,
                    s.positions,
                    wm.shape,
                    42,
                    use_affine_correction=False,
                )
                metric(row, "N", b, wm)
                t = ref[attack, seed]
                assert (
                    row["S_hash"] == t["bits_sha256"]
                    and row["S_errors"] == int(t["errors"])
                    and row["S_nc"] == float(t["nc"])
                ), (name, mark, attack, seed)
                if row["S_choice"] == "identity":
                    assert row["S_hash"] == row["N_hash"]
                if row["M_choice"] == "identity":
                    assert row["M_hash"] == row["N_hash"]
            result.append(row)
    assert len(result) == (10 if mode == "pilot" else 288)
    assert info["S_marked"] == digest(sm.tobytes()) and info["O_marked"] == digest(om.tobytes())
    save(OUT / mode / stem, result)
    return info


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("pilot", "main", "matched")
    (OUT / mode).mkdir(parents=True, exist_ok=True)
    env = check()
    jobs = []
    quality = {(r["image"], r["watermark"]): r for r in load(VERIFIED / "quality.csv")}
    counts = {r["image"]: r for r in load(OUT / "preflight.csv")}
    for item in manifest():
        im = item["image"]
        if mode == "pilot" and im not in ("Lena", "2.1.09", "texmos3.s512"):
            continue
        if mode == "matched" and counts[im]["sift"] == counts[im]["orb"]:
            continue
        jobs.append((item, quality[im, item["watermark"]], mode))
    workers = min(12, len(jobs), int(os.environ.get("WM_WORKERS", "2")))
    print(mode, len(jobs), workers, flush=True)
    start = clock()
    records = []
    with ProcessPoolExecutor(workers) as pool:
        fs = [pool.submit(run, j) for j in jobs]
        for i, f in enumerate(as_completed(fs), 1):
            r = f.result()
            records.append(r)
            save(
                OUT / (mode + "_quality.csv"),
                sorted(records, key=lambda z: (z["image"], z["watermark"])),
            )
            print(
                i,
                r["image"],
                r["watermark"],
                r["S_n"],
                r["O_n"],
                round(clock() - start, 1),
                flush=True,
            )
    env.update(
        seconds=clock() - start,
        workers=workers,
        pairs=len(jobs),
        orb=2000,
        ratio=pipe.SIFT_RATIO_TEST,
        runner=digest(Path(__file__).read_bytes()),
        setup=digest((Path(__file__).parent / "table18_setup.py").read_bytes()),
    )
    (OUT / (mode + "_env.json")).write_text(json.dumps(env, indent=2))
