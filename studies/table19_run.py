"""Table 33. change wavelet bands while preserving spatial bit slots.
Run in order: pilot, prepare, main. One worker per independent image/arm.
"""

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
    io,
    json,
    Path,
    clock,
)
import csv
import sys
import pywt
import os
from functools import lru_cache
from types import SimpleNamespace

OUT = ROOT / "outputs/table19"
MAP = ROOT / "outputs/table19_plan"
ARMS = {
    "A": (184, "HL_LH"),
    "B": (184, "HL_LH_HH"),
    "C": (256, "HL"),
    "D2": (256, "HL_LH"),
    "E": (256, "HL_LH_HH"),
}
REFERENCE = {"A": "A", "B": "A", "C": "D2", "D2": "D2", "E": "D2"}
PILOT = [
    "Original_No_Attack",
    "HistogramEqualization",
    "Rotate_90deg",
    "CornerCrop_25%",
    "Contrast_1.4",
    "Brightness_+60",
    "JPEG_Q80",
    "SaltPepper_0.05",
    "Shear_x_0.1_scale09",
]
BANDS = ["HL", "LH", "HH"]
N = 4096
GROUPS = ["HL_kept", "LH_kept", "HL_moved", "LH_moved"]


@lru_cache(None)
def mapping(arm):
    side, bands = ARMS[arm]
    path = MAP / f"{side}_{bands}.csv"
    meta = next(
        v for v in load(MAP / "maps.csv") if int(v["roi_side"]) == side and v["bands"] == bands
    )
    assert digest(path.read_bytes()) == meta["sha256"]
    rows = load(path)
    assert len(rows) == N and all(
        int(r["slot_after_permutation"]) == i and r["dct_row"] == r["dct_col"] == "1"
        for i, r in enumerate(rows)
    )
    y, x, b = np.array(
        [(int(r["block_row"]), int(r["block_col"]), BANDS.index(r["band"])) for r in rows]
    ).T
    assert len(set(zip(y, x, b))) == N
    assert (y >= 0).all() and (x >= 0).all() and max(x.max(), y.max()) < side // 4
    idx = [(ix, y[ix], x[ix]) for k in range(3) if (ix := np.flatnonzero(b == k)).size]
    return SimpleNamespace(side=side, x=x, y=y, b=b, idx=idx, bands=bands)


@lru_cache(None)
def labels(arm):
    ref = mapping(REFERENCE[arm])
    three = mapping("B" if ref.side == 184 else "E")
    m = mapping(arm)
    for z in (m, three):
        assert np.array_equal(ref.x, z.x) and np.array_equal(ref.y, z.y)
    assert np.array_equal(three.b != ref.b, three.b == 2)
    group = ref.b + 2 * (three.b == 2)
    assert list(np.bincount(group)) == [1366, 1365, 682, 683]
    return group


def plan_for(host, wm, side):
    layout = pipe._roi_layout
    try:
        if side == 256:
            pipe._roi_layout = lambda n: (2048, 256)
        with contextlib.redirect_stdout(io.StringIO()):
            p = pipe.prepare_embedding(host, wm, 12, 42, 0)
    finally:
        pipe._roi_layout = layout
    assert len(p.positions) > 0 and len(p.safe_kp) > 0
    if side == 256:
        assert len(p.positions) == 1
    for (y, x), *rest in p.regions:
        assert x.stop - x.start == y.stop - y.start == side and x.start % 8 == y.start % 8 == 0
    return p


def read_coeff(bands, m):
    out = np.empty((N, 4, 4), float)
    for ix, yy, xx in m.idx:
        out[ix] = pipe._block_view(bands[m.b[ix[0]]])[yy, xx]
    u = pipe._UNPERM
    return pipe.dct(pipe.dct(out[:, u, :][:, :, u], axis=1, norm="ortho"), axis=2, norm="ortho")


def observe(y, m):
    _, (lh, hl, hh) = pywt.swt2(y.astype(float), "haar", level=1)[0]
    return read_coeff((hl, lh, hh), m)[:, 1, 1]


def write_coeff(bands, m, coef):
    p = pipe._PERM
    data = pipe.idct(pipe.idct(coef, axis=1, norm="ortho"), axis=2, norm="ortho")[:, p, :][
        :, :, p
    ]
    out = [band.copy() for band in bands]
    for ix, yy, xx in m.idx:
        pipe._block_view(out[m.b[ix[0]]])[yy, xx] = data[ix]
    return out


class Variant:
    def __init__(self, plan, arm):
        self.plan, self.arm, self.m = plan, arm, mapping(arm)
        self.group = labels(arm)
        self.sources = []
        self.bits = np.stack(plan.roi_bits)
        self.order = np.stack([pipe._roi_order(N, 42, i) for i in range(len(plan.positions))])
        for region, ca, lh, hl, hh, source in plan.regions:
            coef = read_coeff((hl, lh, hh), self.m)
            if arm == "A":
                np.testing.assert_array_equal(coef, source)
            self.sources.append((region, ca, (hl, lh, hh), coef))
        self.locations = [s[0] for s in self.sources]

    def render(self, a, verify=False):
        y, cr, cb = self.plan.channels
        y = y.copy()
        targets = []
        floats = []
        rounded = []
        for bits, (region, ca, bands, src) in zip(self.bits, self.sources):
            coef = src.copy()
            target = pipe._quantize(src[:, 1, 1], bits, a)
            coef[:, 1, 1] = target
            targets.append(target)
            hl, lh, hh = write_coeff(bands, self.m, coef)
            roi = pywt.iswt2([(ca, (lh, hl, hh))], "haar")
            y[region] = np.round(roi).clip(0, 255)
            if verify:
                assert np.array_equal(np.ceil(target / a) % 2, bits)
                np.testing.assert_allclose(
                    read_coeff((hl, lh, hh), self.m), coef, atol=1e-9, rtol=0
                )
                for i, (old, new) in enumerate(zip(bands, (hl, lh, hh))):
                    mask = np.ones((len(old) // 4,) * 2, bool)
                    used = self.m.b == i
                    mask[self.m.y[used], self.m.x[used]] = False
                    assert np.array_equal(
                        pipe._block_view(old)[mask], pipe._block_view(new)[mask]
                    )
                    if used.any():
                        j = np.flatnonzero(used)[-1]
                        block = pipe._block_view(new)[self.m.y[j], self.m.x[j]]
                        np.testing.assert_allclose(
                            pipe.apply_dct2(pipe.redistribute_block(block)), coef[j], atol=1e-9
                        )
                floats.append(observe(roi, self.m))
                rounded.append(observe(y[region], self.m))
        img = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)
        self.target = np.stack(targets)
        self.alpha = a
        if verify:
            self.stages = {
                "float": np.stack(floats),
                "rounded": np.stack(rounded),
                "color": self.receive(img, None),
            }
        return img

    def receive(self, img, matrix):
        if matrix is not None:
            h, w = img.shape[:2]
            img = cv2.warpAffine(
                img,
                cv2.invertAffineTransform(matrix),
                (w, h),
                flags=cv2.INTER_LANCZOS4,
                borderValue=(255, 255, 255),
            )
        y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        return np.stack([observe(y[region], self.m) for region in self.locations])

    def decode(self, img):
        p, b = pipe._registration_candidates(
            img, self.plan.safe_des, self.plan.safe_kp, self.m.side // 2, 0
        )
        v = self.receive(img, p)
        choice = "direct" if p is None else "primary"
        if b is not None:
            alt = self.receive(img, b)
            if pipe._qim_confidence(alt, self.alpha) > pipe._qim_confidence(v, self.alpha):
                v = alt
                choice = "alternate"
        votes = pipe._soft_votes(v, self.alpha)
        restored = np.empty_like(votes)
        for i, order in enumerate(self.order):
            restored[i, order] = votes[i]
        bits = (restored.sum(axis=0) >= 0).astype(np.uint8).reshape(64, 64)
        return bits, v, choice, int(b is not None)

    def drift(self, values):
        # Four disjoint groups defined by two-band origin and three-band reassignment.
        # No reference target enters the decoder.
        residual = np.abs(values - self.target) / self.alpha
        wrong = np.ceil(values / self.alpha) % 2 != self.bits
        rows = []
        for j in range(len(values)):
            sums = np.bincount(self.group, weights=residual[j])
            errors = np.bincount(self.group, weights=wrong[j]).astype(int)
            rows.append((j, *sums, *errors))
        return rows


def init(item):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    host, raw = inputs(item)
    wm = (raw > 127).astype(np.uint8)
    assert wm.shape == (64, 64)
    return host, wm


def match(v, host, a0, ref, initial):
    trace = [(a0, initial)]

    def evaluate(a):
        p = cv2.PSNR(host, v.render(a))
        trace.append((a, p))
        return p

    if abs(initial - ref) > 0.2:
        lo, hi = 1.0, 2.0 * a0
        for i in range(14):
            a = (lo + hi) * 0.5
            if evaluate(a) > ref:
                lo = a
            else:
                hi = a
        best, p = min(trace, key=lambda x: abs(x[1] - ref))
        if abs(p - ref) > 0.2:
            for a in np.linspace(max(1.0, best * 0.85), min(a0 * 2, best * 1.15), 49):
                evaluate(float(a))
    return min(trace, key=lambda x: abs(x[1] - ref))[0], trace


def prepare(job):
    item, q = job
    host, wm = init(item)
    name, mark = item["image"], item["watermark"]
    plans = {s: plan_for(host, wm, s) for s in [184, 256]}
    assert len(plans[184].positions) == int(q["nroi"])
    a0 = int(q["alpha"])
    result = []
    targets = {}
    for k in ["A", "D2", "B", "C", "E"]:
        p = plans[ARMS[k][0]]
        v = Variant(p, k)
        src = v.render(a0, True)
        ps = cv2.PSNR(host, src)
        if k == "A":
            assert digest(src.tobytes()) == q["marked_sha256"] and ps == float(q["psnr"])
            assert np.array_equal(src, p.render(a0))
        if k == REFERENCE[k]:
            targets[k] = ps
        target = targets[REFERENCE[k]]
        a, trace = match(v, host, a0, target, ps)
        for mode, step in [("fixed", a0)] + ([("adjusted", a)] if a != a0 else []):
            img = v.render(step, True)
            value = cv2.PSNR(host, img)
            result.append(
                dict(
                    image=name,
                    watermark=mark,
                    arm=k,
                    mode=mode,
                    side=v.m.side,
                    bands=v.m.bands,
                    alpha=step,
                    ref_alpha=a0,
                    psnr=value,
                    ssim=pipe.ssim_func(host, img, channel_axis=2),
                    ref_psnr=target,
                    gap=value - target,
                    eligible=int(abs(value - target) <= 0.2),
                    matched=int(step == a),
                    nroi=len(p.positions),
                    sift_refs=len(p.safe_kp),
                    origins=json.dumps([(x.start, y.start) for y, x in v.locations]),
                    marked=digest(img.tobytes()),
                    ref_desc=digest(p.safe_des.tobytes()),
                    search=json.dumps(trace),
                )
            )
    return result


def attack_cases(mode):
    cli = dict(pipe.get_attack_scenarios())
    for meta, fn in catalog():
        if mode == "pilot" and meta["attack"] not in PILOT:
            continue
        for seed in SEEDS if meta["nseeds"] == 5 else [0]:
            yield meta, seed, cli[meta["attack"]] if meta["cli"] else fn


def taskname(q):
    return "_".join(q[k] for k in ("image", "watermark", "arm", "mode"))


def run(job):
    item, q, mode = job
    host, wm = init(item)
    k = q["arm"]
    plan = plan_for(host, wm, int(q["side"]))
    v = Variant(plan, k)
    a = float(q["alpha"])
    img = v.render(a, True)
    assert digest(img.tobytes()) == q["marked"]
    assert digest(plan.safe_des.tobytes()) == q["ref_desc"]
    assert json.dumps([(x.start, y.start) for y, x in v.locations]) == q["origins"]
    ident = {z: q[z] for z in ["image", "watermark", "arm", "mode"]}
    if k == "A":
        ref = {
            (r["attack"], int(r["seed"])): r
            for r in load(REF / "runs" / ("new_" + q["image"] + "_" + q["watermark"] + ".csv"))
        }
    rows = []
    drift = []
    for stage, values in v.stages.items():
        for record in v.drift(values):
            drift.append((stage, -1, *record))
    for meta, seed, fn in attack_cases(mode):
        if seed:
            np.random.seed(seed)
        attacked = fn(img)
        bits, values, choice, two = v.decode(attacked)
        row = dict(
            **ident,
            **meta,
            seed=seed,
            errors=int(np.count_nonzero(bits != wm)),
            nc=float(
                np.sum(bits * wm) / (np.sqrt(float(bits.sum()) * float(wm.sum())) + 1e-12)
            ),
            choice=choice,
            two=two,
            bits_hash=digest(bits.tobytes()),
        )
        if k == "A":
            truth = ref[meta["attack"], seed]
            assert (
                row["bits_hash"] == truth["bits_sha256"]
                and row["errors"] == int(truth["errors"])
                and row["nc"] == float(truth["nc"])
            )
        diag = v.drift(values)
        if len(plan.positions) == 1:
            assert sum(diag[0][5:]) == row["errors"]
        for record in diag:
            drift.append((meta["attack"], seed, *record))
        rows.append(row)
    assert digest(img.tobytes()) == q["marked"]
    assert len(rows) == (13 if mode == "pilot" else 288)
    stem = taskname(q)
    d = OUT / mode
    with (d / (stem + ".drift.csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["attack", "seed", "rank"]
            + ["sum_" + g for g in GROUPS]
            + ["err_" + g for g in GROUPS]
        )
        w.writerows(drift)
    save(d / (stem + ".csv"), rows)
    return stem


def pilot(job):
    item, q = job
    variants = prepare(job)
    for one in variants:
        run((item, one, "pilot"))
    return variants


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("pilot", "prepare", "main")
    (OUT / mode).mkdir(parents=True, exist_ok=True)
    env = check()
    items = {(v["image"], v["watermark"]): v for v in manifest()}
    verified = {(r["image"], r["watermark"]): r for r in load(VERIFIED / "quality.csv")}
    assert len(items) == len(verified) == 60
    jobs = [
        (v, verified[key])
        for key, v in items.items()
        if mode != "pilot" or key[0] in ("Lena", "kodim17", "texmos3.s512")
    ]
    if mode == "main":
        records = load(OUT / "prepare_quality.csv")
        prior = json.loads((OUT / "prepare_env.json").read_text())
        assert prior["runner"] == digest(Path(__file__).read_bytes())
        assert len(records) >= 300 and sum(int(r["matched"]) for r in records) == 300
        jobs = [(items[r["image"], r["watermark"]], r, mode) for r in records]
        if "resume" in sys.argv:
            jobs = [
                job
                for job in jobs
                if not all(
                    (OUT / mode / (taskname(job[1]) + ext)).exists()
                    for ext in (".csv", ".drift.csv")
                )
            ]
    workers = min(14, len(jobs), int(os.environ.get("WM_WORKERS", "2")))
    if not workers:
        sys.exit(0)
    start = clock()
    print(mode, len(jobs), workers, flush=True)
    output = []
    with ProcessPoolExecutor(workers) as pool:
        futures = [
            pool.submit({"pilot": pilot, "prepare": prepare, "main": run}[mode], j)
            for j in jobs
        ]
        for i, f in enumerate(as_completed(futures), 1):
            try:
                result = f.result()
            except BaseException:
                for x in futures:
                    x.cancel()
                raise
            if mode != "main":
                output += result
                save(OUT / (mode + "_quality.csv"), sorted(output, key=taskname))
                if mode == "pilot" or i % 10 == 0:
                    print(
                        i,
                        len(output),
                        sum(1 - r["eligible"] for r in output if r["matched"]),
                        round(clock() - start, 1),
                        flush=True,
                    )
            else:
                with (OUT / "progress.log").open("a") as h:
                    print(i, len(jobs), result, round(clock() - start, 1), file=h)
                if i % 10 == 0 or i == len(jobs):
                    print(i, len(jobs), result, round(clock() - start, 1), flush=True)
    env.update(
        seconds=clock() - start,
        workers=workers,
        jobs=len(jobs),
        pywt=pywt.__version__,
        runner=digest(Path(__file__).read_bytes()),
        maps=digest((MAP / "maps.csv").read_bytes()),
    )
    (OUT / (mode + "_env.json")).write_text(json.dumps(env, indent=2))

# Shared dependencies imported explicitly by the study workers.
__all__ = ["digest", "load", "save"]
