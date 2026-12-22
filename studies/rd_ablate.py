"""Controlled variants, frozen D strengths, paired attacks, and receiver vote diagnostics."""

from rd_core import (
    OUT,
    apply,
    clock,
    contextlib,
    cv2,
    digest,
    getmain,
    io,
    jobs,
    metrics,
    np,
    pipe,
    poolrun,
    refs,
    scenarios,
    sys,
    writecsv,
    writejson,
)

A = OUT / "ablation"


def variant(host, wm, p, label):
    # All changes are local to this plan or worker and only affect the indicated factor.
    if label == "D":
        return p
    if label == "Shared":
        return p._replace(roi_bits=(p.roi_bits[0],) * len(p.positions))
    N = 12
    if label.startswith("N"):
        N = int(label[1:])
    if label.endswith("_one"):
        N = 1
    calc = pipe.calculate_entropy
    try:
        if label.startswith("Var"):
            pipe.calculate_entropy = lambda patch: float(patch.var())
        if label.startswith("Rand"):
            rng = np.random.default_rng(int(label.split("_")[0][4:]))
            # prepare_embedding caches one score per distinct grid origin.
            pipe.calculate_entropy = lambda patch: float(rng.random())
        with contextlib.redirect_stdout(io.StringIO()):
            new = pipe.prepare_embedding(host, wm, N, 42, 0)
    finally:
        pipe.calculate_entropy = calc
    assert np.array_equal(new.safe_des, p.safe_des)
    assert [x.pt for x in new.safe_kp] == [x.pt for x in p.safe_kp]
    if label.startswith("N"):
        assert [x.pt for x in new.positions] == [x.pt for x in p.positions[:N]]
    return new


def votes(got, plan, alpha, wm, shared):
    storage = []
    old = pipe._soft_votes

    def record(values, a):
        votes = old(values, a)
        storage.append(votes)
        return votes

    try:
        pipe._soft_votes = record
        b = pipe.extract_watermark(
            got,
            plan.safe_des,
            plan.safe_kp,
            alpha,
            plan.positions,
            wm.shape,
            42,
            shared_permutation=shared,
        )
    finally:
        pipe._soft_votes = old
    assert len(storage) == 1
    v = storage[0]
    rb = np.empty_like(v)
    for i in range(len(v)):
        rb[i, pipe._roi_order(wm.size, 42, 0 if shared else i)] = v[i]
    assert np.array_equal(b.ravel(), rb.sum(axis=0) >= 0)
    positive = rb >= 0
    score = 2 * positive.sum(axis=0) - len(v)
    hard = (score >= 0).reshape(wm.shape).astype(np.uint8)
    first = (positive[0]).reshape(wm.shape)
    tie = score.reshape(wm.shape) == 0
    info = metrics(b, wm)
    h = metrics(hard, wm)
    info.update(
        hard_errors=h["errors"],
        hard_nc=h["nc"],
        ties=int(tie.sum()),
        soft_fixed=int(((b == wm) & (hard != wm)).sum()),
        soft_added=int(((b != wm) & (hard == wm)).sum()),
        tie0_errors=int(np.count_nonzero((score > 0) != wm.ravel())),
        tie_first_errors=int(np.count_nonzero(np.where(tie, first, hard) != wm)),
        non_tie_changes=int(((hard != b) & ~tie).sum()),
    )
    assert h["errors"] - info["errors"] == info["soft_fixed"] - info["soft_added"]
    if len(v) == 1:
        assert h["errors"] == info["errors"] and not tie.any()
    return info, b, hard


def run(job):
    item, q, labels, mode = job
    image, mark = q["image"], q["watermark"]
    base = image + "_" + mark
    root = A / mode if mode == "pilot" else A
    root.mkdir(parents=True, exist_ok=True)
    if all((root / k / (base + ".json")).exists() for k in labels):
        return "saved " + base
    host, wm, p, a, dmark = getmain(item, q)
    archive = refs(image, mark)
    baseline = [x.pt for x in p.positions]
    used = {}
    successes = []
    for label in labels:
        path = root / label / (base + ".json")
        if path.exists():
            continue
        begin = clock()
        plan = variant(host, wm, p, label)
        marked = plan.render(a)
        n = len(plan.positions)
        assert n
        sha = digest(marked.tobytes())
        coords = [x.pt for x in plan.positions]
        ref = sha == q["marked_sha256"]
        shared = label == "Shared"
        if label in ("D", "N3"):
            assert ref
        if shared and n == 1:
            assert ref
        info = dict(
            image=image,
            watermark=mark,
            method=label,
            alpha=a,
            nroi=n,
            nbase=len(baseline),
            coords=coords,
            same_positions=coords == baseline,
            marked=sha,
            same_marked=ref,
            psnr=cv2.PSNR(host, marked),
            ssim=float(pipe.ssim_func(host, marked, channel_axis=2)),
        )
        rows = []
        alias = (sha, str(coords), shared and n > 1)
        if alias in used:
            rows = used[alias]
            info["reuse"] = rows[0]["origin"]
        else:
            info["reuse"] = ""
            softbits = []
            hardbits = []
            for attack, fam, seed, fn in scenarios():
                if mode == "pilot" and attack not in [
                    "Original_No_Attack",
                    "JPEG_Q80",
                    "Rotate_30deg",
                    "CenterCrop_20%",
                    "Shear_x_0.1",
                    "SaltPepper_0.05",
                ]:
                    continue
                recv = apply(fn, marked, seed)
                m, b, h = votes(recv, plan, a, wm, shared)
                if ref:
                    assert archive[attack, seed]["bits_sha256"] == m["hash"], (
                        base,
                        label,
                        attack,
                        seed,
                    )
                rows.append(dict(origin=label, attack=attack, family=fam, seed=seed, **m))
                softbits.append(np.packbits(b))
                hardbits.append(np.packbits(h))
            assert len(rows) == (10 if mode == "pilot" else 288)
            assert digest(marked.tobytes()) == sha
            used[alias] = rows
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path.with_suffix(".npz"), soft=softbits, hard=hardbits)
        writecsv(path.with_suffix(".csv"), rows)
        info.update(seconds=clock() - begin, records=len(rows))
        writejson(path, info)
        successes.append(label)
    return [base, *successes]


def tasks(mode):
    data = jobs()
    if mode == "pilot":
        data = [z for z in data if z[0]["image"] in ["Female", "2.1.09", "Lena"]]
    if mode in ["pilot", "base"]:
        labs = ["D", "N3", "N2", "N1", "Shared", "Var"]
        if mode == "pilot":
            labs += ["Rand42", "Var_one", "Rand42_one"]
        tasks = [(item, q, labs, mode) for item, q in data]
    else:
        assert mode in ["random", "one", "both", "varone"]
        labels = (
            [["Var_one"]]
            if mode == "varone"
            else [
                [
                    f"Rand{i}" + suffix
                    for suffix in (
                        ["", "_one"] if mode == "both" else ["_one" if mode == "one" else ""]
                    )
                ]
                for i in range(42, 52)
            ]
        )
        tasks = [(item, q, labels_, mode) for labels_ in labels for item, q in data]
    # Greedy load balancing by image pixels. Keep matching RNG seeds for the two logos.
    count = 6 if mode == "pilot" else 12
    jobsort = sorted(
        tasks, key=lambda t: -int(t[0]["source_width"]) * int(t[0]["source_height"])
    )
    return jobsort, count


if __name__ == "__main__":
    mode = sys.argv[1]
    items, count = tasks(mode)
    poolrun("ablation_" + mode, run, items, count)
