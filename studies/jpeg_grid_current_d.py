"""Matched JPEG grid test for the current D implementation. No production edits."""

from study_inputs import (
    ROOT,
    CODE,
    manifest,
    inputs,
    digest,
    cv2,
    np,
    pywt,
    contextlib,
    io,
    json,
    csv,
    clock,
    patch,
    ProcessPoolExecutor,
)
from models import watermark_pipeline as p
from functools import partial
from pathlib import Path
import argparse
import platform

DST = ROOT / "outputs/jpeg_grid_D"
REF = ROOT / "outputs/config_d_verification"
ALIGN = p.align_roi_center_to_jpeg_grid
SIDE = 184
HALF = 92
SEED = 42
QS = [0, 40, 50, 60, 70, 80, 90, 100]


def read(f):
    with f.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def save(f, data):
    with f.open("w", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


def select(plan):
    # Same selection rule as the earlier paired test: entropy at the snapped site.
    y = plan.channels[0]
    h, w = y.shape
    cache = {}
    candidates = []
    for idx, keypoint in enumerate(plan.safe_kp):
        x, cy = map(round, keypoint.pt)
        sx, sy, left, t, r, b = ALIGN(x, cy, HALF, w, h)
        assert 0 <= x - HALF and x + HALF <= w and 0 <= cy - HALF and cy + HALF <= h
        if (left, t) not in cache:
            cache[left, t] = p.calculate_entropy(y[t:b, left:r])
        candidates.append((cache[left, t], idx, (sx, sy), (x, cy)))
    pairs = []
    for ent, i, snap, raw in sorted(candidates, key=lambda z: z[0], reverse=True):
        if any(
            abs(x - u) < SIDE and abs(y - v) < SIDE
            for _, _, s, r in pairs
            for (x, y), (u, v) in ((snap, s), (raw, r))
        ):
            continue
        pairs.append((ent, i, snap, raw))
        if len(pairs) == len(plan.positions):
            break
    assert 0 < len(pairs) <= len(plan.positions)
    return pairs


def relocated(plan, centers):
    regions, positions = [], []
    y = plan.channels[0]
    for x, cy in centers:
        region = np.s_[cy - HALF : cy + HALF, x - HALF : x + HALF]
        assert y[region].shape == (SIDE, SIDE)
        ca, (lh, hl, hh) = pywt.swt2(y[region].astype(float), "haar", level=1)[0]
        regions.append((region, ca, lh, hl, hh, p._block_dct(hl, lh, 2048)))
        positions.append(cv2.KeyPoint(float(x), float(cy), 1.0))
    return plan._replace(
        positions=positions,
        regions=regions,
        roi_bits=plan.roi_bits[: len(regions)],
        selected_des=None,
    )


def decode(got, plan, wm, alpha, grid):
    # Scope override to a single process and call. Both arms use the D decoder.
    with patch.object(p, "align_roi_center_to_jpeg_grid", partial(ALIGN, grid=grid)):
        for point, region in zip(plan.positions, plan.regions):
            x, y = map(int, point.pt)
            box = p.align_roi_center_to_jpeg_grid(x, y, HALF, got.shape[1], got.shape[0])
            assert box[2:] == (
                region[0][1].start,
                region[0][0].start,
                region[0][1].stop,
                region[0][0].stop,
            )
        return p.extract_watermark(
            got, plan.safe_des, plan.safe_kp, alpha, plan.positions, wm.shape, SEED, True
        )


def measure(got, plan, wm, a, grid, base):
    regions = [r[0] for r in plan.regions]
    val = p._received_coefficients(got, None, regions, 2048, plan.carriers)
    if base is None:
        base = val
    assert val.shape == (len(regions), 4096)
    restored = np.empty_like(val)
    for i, votes in enumerate(p._soft_votes(val, a)):
        restored[i, p._roi_order(wm.size, SEED, i)] = votes
    direct = (restored.sum(axis=0) >= 0).reshape(wm.shape)
    recovered = decode(got, plan, wm, a, grid)
    errors = int(np.count_nonzero(recovered != wm))
    nc = float(
        np.sum(wm * recovered) / (np.sqrt(float(wm.sum()) * float(recovered.sum())) + 1e-12)
    )
    row = dict(
        errors=errors,
        ber_pct=100 * errors / wm.size,
        nc=nc,
        direct_ber_pct=100 * np.mean(direct != wm),
        bits_sha256=digest(recovered.tobytes()),
    )
    delta = np.abs(val - base)
    flip = (np.ceil(val / a) % 2) != (np.ceil(base / a) % 2)
    for label, sl in [
        ("both", slice(None)),
        ("hl", slice(0, None, 2)),
        ("lh", slice(1, None, 2)),
    ]:
        row["mae_" + label] = float(delta[:, sl].mean())
        row["rmse_" + label] = float(np.sqrt(np.mean(delta[:, sl] ** 2)))
        row["flip_pct_" + label] = float(100 * flip[:, sl].mean())
    return row, base


def run(args):
    item, ref, qualities = args
    name, mark = item["image"], item["watermark"]
    host, raw = inputs(item)
    wm = (raw > 127).astype(np.uint8)
    a = int(float(ref["alpha"]))
    assert (
        wm.shape == (64, 64)
        and p._roi_layout(wm.size) == (2048, 184)
        and p.COEFF_POS == [(1, 1)]
    )
    with contextlib.redirect_stdout(io.StringIO()):
        plan = p.prepare_embedding(host, wm, 12, SEED, 0)
        native = plan.render(a)
    assert digest(native.tobytes()) == ref["marked_sha256"] and len(plan.positions) == int(
        ref["nroi"]
    )
    assert cv2.PSNR(host, native) == float(ref["psnr"])
    assert float(p.ssim_func(host, native, channel_axis=2)) == float(ref["ssim"])
    refbits = {r["attack"]: r for r in read(REF / "runs" / f"new_{name}_{mark}.csv")}
    pairs = select(plan)
    sites = []
    common = dict(
        image=name, watermark=mark, alpha=a, n_native=len(plan.positions), n_paired=len(pairs)
    )
    for rank, (ent, k, (sx, sy), (x, y)) in enumerate(pairs):
        sites.append(
            dict(
                **common,
                rank=rank,
                keypoint=k,
                entropy=ent,
                x=x,
                y=y,
                sx=sx,
                sy=sy,
                dx=sx - x,
                dy=sy - y,
                already_aligned=int((x, y) == (sx, sy)),
                phase_x=(x - HALF) % 8,
                phase_y=(y - HALF) % 8,
            )
        )
    checks = []
    rows = []
    for label, idx, grid in [("on", 2, 8), ("off", 3, 1)]:
        xy = [r[idx] for r in pairs]
        arm = relocated(plan, xy)
        img = arm.render(a)
        same = np.array_equal(img, native)
        if xy == [tuple(map(int, x.pt)) for x in plan.positions]:
            assert same
        psnr = cv2.PSNR(host, img)
        ssim = float(p.ssim_func(host, img, channel_axis=2))
        base = None
        for q in qualities:
            key = f"JPEG_Q{q}" if q else "Original_No_Attack"
            got = p.attack_jpeg(img, q) if q else img
            res, base = measure(got, arm, wm, a, grid, base)
            if label == "on":
                # Independent native call without any patch, including native-only layouts.
                original = p.attack_jpeg(native, q) if q else native
                bits = p.extract_watermark(
                    original,
                    plan.safe_des,
                    plan.safe_kp,
                    a,
                    plan.positions,
                    wm.shape,
                    SEED,
                    True,
                )
                sha = digest(bits.tobytes())
                assert sha == refbits[key]["bits_sha256"], (name, mark, key)
                if same:
                    assert res["bits_sha256"] == sha
                checks.append(
                    dict(
                        **common,
                        attack=key,
                        native_sha256=ref["marked_sha256"],
                        native_bits_sha256=sha,
                        paired_equals_native=int(same),
                    )
                )
            rows.append(
                dict(
                    **common,
                    arm=label,
                    q=q,
                    attack=key,
                    psnr=psnr,
                    ssim=ssim,
                    marked_sha256=digest(img.tobytes()),
                    **res,
                )
            )
    return rows, sites, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    start = clock()
    out = DST / "pilot" if args.pilot else DST
    out.mkdir(parents=True, exist_ok=True)
    assert Path(p.__file__).resolve() == (CODE / "models/watermark_pipeline.py").resolve()
    env = json.loads((REF / "environment.json").read_text())
    sources = {
        path: digest((ROOT / path).read_bytes())
        for path in env["sha256"]
        if path.endswith(".py")
    }
    assert all(v == env["sha256"][k] for k, v in sources.items())
    refs = {(r["image"], r["watermark"]): r for r in read(REF / "quality.csv")}
    jobs = [
        (m, refs[m["image"], m["watermark"]], [0, 80] if args.pilot else QS)
        for m in manifest()
        if not args.pilot or m["image"] in ("2.1.09", "1.1.08")
    ]
    assert len(jobs) == (4 if args.pilot else 60)
    records, sites, checks = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (data, coords, verify) in enumerate(pool.map(run, jobs), 1):
            records.extend(data)
            sites.extend(coords)
            checks.extend(verify)
            if i % 5 == 0 or args.pilot:
                print(
                    i,
                    verify[0]["image"],
                    verify[0]["watermark"],
                    verify[0]["n_native"],
                    verify[0]["n_paired"],
                    round(clock() - start, 2),
                    flush=True,
                )
    assert (
        len(set((r["image"], r["watermark"], r["arm"], r["q"]) for r in records))
        == len(records)
        == 2 * len(checks)
    )
    assert len(records) == (16 if args.pilot else 960)
    save(out / "results.csv", records)
    save(out / "sites.csv", sites)
    save(out / "native_checks.csv", checks)
    info = dict(
        seconds=clock() - start,
        workers=args.workers,
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        pywt=pywt.__version__,
        sha256=sources,
        script_sha256=digest(Path(__file__).read_bytes()),
        records=len(records),
        native_checks=len(checks),
    )
    (out / "environment.json").write_text(json.dumps(info, indent=2))
    print("OK", len(records), "paired arm results;", len(checks), "native checks.")


if __name__ == "__main__":
    main()

# Shared dependencies imported explicitly by the study workers.
__all__ = ["np"]
