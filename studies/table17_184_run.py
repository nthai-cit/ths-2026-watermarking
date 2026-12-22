"""Table 27a. Haar RDWT vs DWT, same 184 ROI, 1024 bits, same SIFT registration.
The wavelet study runs the pilot before the full matched analysis.
"""

import os
from table18_setup import (
    pipe,
    cv2,
    np,
    check,
    VERIFIED,
    ROOT,
    REF,
    manifest,
    inputs,
    digest,
    load,
    save,
    catalog,
    SEEDS,
    ProcessPoolExecutor,
    as_completed,
    contextlib,
    json,
    Path,
    clock,
)
import pywt
import sys
from types import SimpleNamespace

OUT = ROOT / "outputs" / "table17_184"
# Uniformly thin the 529 spatial cells to 512. Same 8x8 support cells in both arms.
cells = ((2 * np.arange(512) + 1) * 529) // 1024
rr, cc = np.divmod(cells, 23)
assert len(set(cells)) == 512 and cells.min() == 0 and cells.max() == 528
assert pipe.COEFF_POS == [(1, 1)]
P = pipe._PERM
U = pipe._UNPERM
BASE = pipe.pywt
LAYOUT = pipe._roi_layout
DCT = pipe._block_dct
PUT = pipe._put_blocks
REGISTER = pipe._registration_candidates


def location(band):
    assert band.shape in [(184, 184), (92, 92)]
    step = len(band) // 92
    return rr * step, cc * step


def forward(hl, lh, count):
    assert count == 512
    idx = location(hl)
    block = np.stack([pipe._block_view(a)[idx] for a in (hl, lh)], axis=1)
    block = block.reshape(-1, 4, 4)[:, U, :][:, :, U]
    return pipe.dct(pipe.dct(block, axis=1, norm="ortho"), axis=2, norm="ortho")


def inverse(hl, lh, coeffs):
    block = pipe.idct(pipe.idct(coeffs, axis=1, norm="ortho"), axis=2, norm="ortho")
    block = block[:, P, :][:, :, P]
    x, y = hl.copy(), lh.copy()
    idx = location(x)
    pipe._block_view(x)[idx] = block[::2]
    pipe._block_view(y)[idx] = block[1::2]
    return x, y


def dwt(img, name, level):
    assert level == 1
    return [pywt.dwt2(img, name, mode="periodization")]


def idwt(data, name):
    return pywt.idwt2(data[0], name, mode="periodization")


DW = SimpleNamespace(swt2=dwt, iswt2=idwt)


@contextlib.contextmanager
def transform(tag):
    # Process-local adapters. Reuse stock rendering, registration, QIM and voting.
    prev = pipe.pywt, pipe._roi_layout, pipe._block_dct, pipe._put_blocks
    pipe.pywt = BASE if tag == "R" else DW
    pipe._roi_layout = lambda length: (512, 184)
    pipe._block_dct = forward
    pipe._put_blocks = inverse
    try:
        yield
    finally:
        pipe.pywt, pipe._roi_layout, pipe._block_dct, pipe._put_blocks = prev


def verify(plan, wm, alpha):
    region, ca, lh, hl, hh, source = plan.regions[0]
    y = plan.channels[0][region].astype(float)
    assert y.shape == (184, 184)
    np.testing.assert_allclose(pipe.pywt.iswt2([(ca, (lh, hl, hh))], "haar"), y, atol=1e-9)
    if len(ca) == 92:
        approx, (v, h, d) = pywt.swt2(y, "haar", level=1)[0]
        for a, b in zip([ca, lh, hl, hh], [approx, v, h, d]):
            np.testing.assert_allclose(a, b[::2, ::2], atol=1e-10)
    for j in (0, 1, 254, 511, 1022, 1023):
        a = hl if j % 2 == 0 else lh
        i, k = location(a)
        blk = pipe._block_view(a)[i[j // 2], k[j // 2]]
        np.testing.assert_allclose(
            pipe.apply_dct2(pipe.redistribute_block(blk)), source[j], atol=1e-9
        )
    z = source.copy()
    z[plan.carriers] = pipe._quantize(z[plan.carriers], plan.roi_bits[0], alpha)
    a, b = inverse(hl, lh, z)
    np.testing.assert_allclose(forward(a, b, 512), z, atol=1e-9)
    bits = (pipe._soft_votes(z[plan.carriers], alpha) >= 0).astype(np.uint8)
    assert np.array_equal(
        pipe.unscramble_watermark(bits, pipe._roi_order(1024, 42, 0), wm.shape), wm
    )
    # Check that unused blocks did not change, including the other RDWT grid phases.
    for before, after in ((hl, a), (lh, b)):
        mask = np.zeros((len(before) // 4,) * 2, bool)
        mask[location(before)] = True
        assert np.array_equal(pipe._block_view(before)[~mask], pipe._block_view(after)[~mask])


def get_bits(img, plan, alpha, wm, affine=True):
    return pipe.extract_watermark(
        img,
        plan.safe_des,
        plan.safe_kp,
        alpha,
        plan.positions,
        wm.shape,
        42,
        use_affine_correction=affine,
    )


def error_count(bits, wm):
    return int(np.count_nonzero(bits != wm))


def close_psnr(plan, host, target, upper):
    """Bisection on clean PSNR only, no recovery or attack data."""
    lo, hi = 1.0, float(upper) * 2
    best = None
    for _ in range(14):
        alpha = (lo + hi) / 2
        img = plan.render(alpha)
        p = cv2.PSNR(host, img)
        if best is None or abs(p - target) < best[0]:
            best = (abs(p - target), alpha, img)
        if p > target:
            lo = alpha
        else:
            hi = alpha
    return best[1:]


def match_plans(rd, dw, host, alpha, target):
    # Quantization and rounding can skip a PSNR level. If so, search both arms
    # locally with the same number of clean renders. Prefer a pair near the anchor.
    with transform("D"):
        dm, im = close_psnr(dw, host, target, alpha)
        dp = cv2.PSNR(host, im)
    if abs(dp - target) <= 0.2:
        return dm, im, alpha

    def grid(plan, tag, anchor):
        with transform(tag):
            return [
                (float(a), cv2.PSNR(host, plan.render(a)))
                for a in np.linspace(0.85 * anchor, 1.15 * anchor, 49)
            ]

    r = grid(rd, "R", alpha)
    d = grid(dw, "D", dm)
    _, a, b = min(
        ((abs(p - q) > 0.2, abs(p - target) + abs(q - target) + abs(p - q)), a, b)
        for a, p in r
        for b, q in d
    )
    with transform("D"):
        return b, dw.render(b), a


def logo32(raw):
    small = (cv2.resize(raw, (32, 32), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
    assert small.shape == (32, 32) and 0 < small.sum() < 1024
    return small


def study(job):
    item, q, mode = job
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    name, mark = item["image"], item["watermark"]
    host, raw = inputs(item)
    full = (raw > 127).astype(np.uint8)
    assert full.shape == (64, 64)
    wm = logo32(raw)
    alpha = int(q["alpha"])
    info = dict(image=name, watermark=mark)
    cli = dict(pipe.get_attack_scenarios())
    cases = []
    for meta, fn in catalog():
        attack = meta["attack"]
        if mode == "pilot" and attack not in (
            "Original_No_Attack",
            "JPEG_Q80",
            "Rotate_30deg",
            "CenterCrop_20%",
            "SaltPepper_0.05",
            "Shear_x_0.1_scale09",
        ):
            continue
        for seed in SEEDS if meta["nseeds"] == 5 else [0]:
            cases.append((dict(**info, **meta, seed=seed), cli[attack] if meta["cli"] else fn))
    assert len(cases) == (10 if mode == "pilot" else 288)
    info.update(logo_sha256=digest(wm.tobytes()), ones=int(wm.sum()))
    original = pipe.prepare_embedding(host, full, 12, 42, 0)
    sm = original.render(alpha)
    assert digest(sm.tobytes()) == q["marked_sha256"]
    if mode == "pilot":
        old = {
            (r["attack"], int(r["seed"])): r
            for r in load(REF / "runs" / ("new_" + name + "_" + mark + ".csv"))
        }
        for row, fn in cases:
            if row["seed"]:
                np.random.seed(row["seed"])
            b = get_bits(fn(sm), original, alpha, full)
            assert digest(b.tobytes()) == old[row["attack"], row["seed"]]["bits_sha256"]
    # R prepares the reference plan. M selects the strength used by A.
    original_plan = adjusted = None
    for tag in ("R", "D", "M", "A"):
        if tag == "A" and adjusted == alpha:
            for key in list(info):
                if key.startswith("R_"):
                    info["A_" + key[2:]] = info[key]
            for row, _ in cases:
                for key in list(row):
                    if key.startswith("R_"):
                        row["A_" + key[2:]] = row[key]
            continue
        with transform("R" if tag == "A" else tag):
            if tag == "A":
                plan = original_plan
                a, img = adjusted, plan.render(adjusted)
            elif tag != "M":
                plan = pipe.prepare_embedding(host, wm, 1, 42, 0)
                assert plan.regions[0][0] == original.regions[0][0]
                assert np.array_equal(original.safe_des, plan.safe_des)
                assert len(plan.positions) == 1 and len(plan.safe_kp) > 0
                verify(plan, wm, alpha)
                if tag == "R":
                    original_plan = plan
                    y, x = plan.regions[0][0]
                    assert x.start % 8 == y.start % 8 == 0
                    info.update(left=x.start, top=y.start, sift_refs=len(plan.safe_kp))
                else:
                    assert plan.regions[0][0] == original_plan.regions[0][0]
                    assert np.array_equal(plan.safe_des, original_plan.safe_des)
                    assert [p.pt for p in plan.safe_kp] == [p.pt for p in original_plan.safe_kp]
                    assert np.array_equal(plan.roi_bits[0], original_plan.roi_bits[0])
                a, img = alpha, plan.render(alpha)
            else:
                a, img, adjusted = match_plans(original_plan, plan, host, alpha, info["R_psnr"])
            prefix = tag + "_"
            assert pipe.pywt is (BASE if tag in ("R", "A") else DW)
            assert pipe._roi_layout(1024) == (512, 184)
            assert np.array_equal(img, plan.render(a))
            info[prefix + "alpha"] = a
            info[prefix + "psnr"] = cv2.PSNR(host, img)
            info[prefix + "ssim"] = pipe.ssim_func(host, img, channel_axis=2)
            info[prefix + "hash"] = digest(img.tobytes())
            info[prefix + "direct_err"] = error_count(get_bits(img, plan, a, wm, False), wm)
            trace = []

            def register(*args):
                p, b = REGISTER(*args)
                trace.append((int(p is None), int(b is not None)))
                return p, b

            pipe._registration_candidates = register
            try:
                for row, fn in cases:
                    if row["seed"]:
                        np.random.seed(row["seed"])
                    attacked = fn(img)
                    bits = get_bits(attacked, plan, a, wm)
                    row[prefix + "direct"], row[prefix + "two"] = trace[-1]
                    row[prefix + "errors"] = error_count(bits, wm)
                    row[prefix + "nc"] = float(
                        np.sum(bits * wm)
                        / (np.sqrt(float(bits.sum()) * float(wm.sum())) + 1e-12)
                    )
                    row[prefix + "hash"] = digest(bits.tobytes())
            finally:
                pipe._registration_candidates = REGISTER
            assert len(trace) == len(cases)
            assert digest(img.tobytes()) == info[prefix + "hash"]
    info["psnr_gap"] = info["M_psnr"] - info["A_psnr"]
    save(OUT / mode / (name + "_" + mark + ".csv"), [r for r, _ in cases])
    return info


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("pilot", "main")
    (OUT / mode).mkdir(parents=True, exist_ok=True)
    env = check()
    quality = {(r["image"], r["watermark"]): r for r in load(VERIFIED / "quality.csv")}
    jobs = [
        (item, quality[item["image"], item["watermark"]], mode)
        for item in manifest()
        if mode != "pilot" or item["image"] in ("Lena", "2.1.09", "texmos3.s512")
    ]
    assert len(jobs) == (6 if mode == "pilot" else 60)
    workers = min(14, len(jobs), int(os.environ.get("WM_WORKERS", "2")))
    start = clock()
    print(mode, len(jobs), workers, flush=True)
    records = []
    with ProcessPoolExecutor(workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(study, j) for j in jobs]), 1):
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
                *(round(r[t + "_psnr"], 3) for t in "RDM"),
                *(r[t + "_direct_err"] for t in "RDM"),
                round(clock() - start, 1),
                flush=True,
            )

    env.update(
        seconds=clock() - start,
        workers=workers,
        pairs=len(jobs),
        pywt=pywt.__version__,
        runner=digest(Path(__file__).read_bytes()),
        protocol="R RDWT D DWT fixed alpha from Table 9. A RDWT M DWT matched PSNR",
        side=184,
        payload=1024,
        resize="INTER_AREA then >127",
    )
    (OUT / (mode + "_env.json")).write_text(json.dumps(env, indent=2))
