"""Additional host stress test. Respect identity fallback for sparse reference data."""

from rd_core import (
    CODE,
    OUT,
    ROOT,
    apply,
    contextlib,
    ctf5,
    cv2,
    decode,
    digest,
    getmain,
    io,
    jobs,
    load,
    metrics,
    np,
    pipe,
    poolrun,
    prepare,
    refs,
    scenarios,
    writejson,
)
from external_inputs import source

T = OUT / "texture"


def textured(job):
    kind, name, mark, item, q = job
    base = kind + "_" + name + "_" + mark
    path = T / "pairs" / (base + ".json")
    if path.exists():
        return "saved " + base
    main = kind == "main"
    if main:
        host, wm, p, a, img = getmain(item, q)
        archive = refs(name, mark)
        origin = item["source_path"]
    else:
        host, origin, h = source(name, kind)
        assert digest(host.tobytes()) == item["bgr_sha256"]
        raw = cv2.imread(str(CODE / "data/watermark" / (mark + ".png")), 0)
        wm = (raw > 127).astype(np.uint8)
        p = prepare(host, wm, False)
        assert len(p.safe_kp) == int(item["safe_points"]) and len(p.positions) == int(
            item["nroi"]
        )
    y = p.channels[0].astype("float64")
    radius = min(host.shape[0] // 2, host.shape[1] // 2) - 102
    sd = np.sqrt(np.maximum(0, cv2.blur(y * y, (9, 9)) - cv2.blur(y, (9, 9)) ** 2))
    n = len(p.positions)
    refs_ = len(p.safe_kp)
    info = dict(
        group=kind,
        image=name,
        watermark=mark,
        height=len(y),
        width=y.shape[1],
        origin=origin,
        source=digest(host.tobytes()),
        nroi=n,
        points=refs_,
        density=refs_ * 1e5 / (np.pi * radius**2),
        entropy=pipe.calculate_entropy(p.channels[0]),
        local_sd=sd.mean(),
        luma_var=y.var(),
        status="no_roi"
        if not n
        else "too_few_references"
        if refs_ < pipe.MIN_AFFINE_MATCHES
        else "ok",
        alpha=None,
        J=None,
        marked=None,
        psnr=None,
        ssim=None,
    )
    rows = []
    trials = []
    if n:
        if main:
            info["J"] = float(q["J"])
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                a, j, trials = ctf5.optimize_alpha_ctf5(host, raw, 12, 42, True)
            assert len(trials) == 5
            info["J"] = j
            img = p.render(a)
            f = T / "marked" / (base + ".png")
            f.parent.mkdir(exist_ok=True, parents=True)
            assert cv2.imwrite(str(f), img)
        info.update(
            alpha=int(a),
            marked=digest(img.tobytes()),
            psnr=cv2.PSNR(host, img),
            ssim=pipe.ssim_func(host, img, channel_axis=2),
        )
        for op, fam, seed, fn in scenarios("texture"):
            recv = apply(fn, img, seed)
            b, z = decode(recv, p, p.positions, a, wm.shape, [], False)
            z.pop("visible")
            z.pop("repeated")
            if refs_ < pipe.MIN_AFFINE_MATCHES:
                z["kp"] = None
            m = metrics(b, wm)
            if main:
                assert archive[op, seed]["bits_sha256"] == m["hash"]
            rows.append(
                dict(group=kind, image=name, watermark=mark, attack=op, family=fam, **z, **m)
            )
        assert len(rows) == 13
    writejson(path, dict(info=info, results=rows, trials=trials))
    return base + " " + info["status"]


if __name__ == "__main__":
    tasks = [
        (r["group"], r["image"], r["watermark"], r, None)
        for r in load(ROOT / "outputs/adaptive_validation/external_hosts.csv")
    ]
    tasks.extend(("main", q["image"], q["watermark"], it, q) for it, q in jobs())
    poolrun("texture", textured, tasks, 10)
