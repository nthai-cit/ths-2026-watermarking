"""Independent text harness. Run pilot then full. No change to production D."""

import rd_core as core
from rd_core import (
    Path,
    ROOT,
    apply,
    clock,
    contextlib,
    ctf5,
    cv2,
    digest,
    inputs,
    io,
    json,
    load,
    manifest,
    np,
    pipe,
    poolrun,
    prepare,
    scenarios,
    sys,
    writecsv,
    writejson,
)

BASE = ROOT / "outputs" / "review_after_ctf5" / "revision90"
core.OUT = BASE
MSG = (
    "Image record 2026. Laboratory reference for the distribution of digital photographs. "
    "This message identifies the archived copy and its original source for future reference."
)[:160]
assert len(MSG) == 160
BITS = np.unpackbits(np.frombuffer(MSG.encode("ascii"), np.uint8))
PILOT = [
    "Original_No_Attack",
    "JPEG_Q80",
    "SaltPepper_0.05",
    "Rotate_30deg",
    "CenterCrop_20%",
    "Shear_x_0.1",
]


def uncoded(frame):
    out = np.zeros_like(frame)
    out.flat[:3840:3] = BITS
    return out


def readback(b, majority):
    tri = b.flatten()[:4095].reshape(-1, 3)
    decoded = (tri.sum(1) >= 2).astype(np.uint8) if majority else tri[:, 0]
    by = np.packbits(decoded[:1360]).tobytes().split(b"\0")[0]
    if majority:
        assert pipe.bin_image_to_text(b).encode("latin1") == by
    errors = int((decoded[:1280] != BITS).sum())
    return dict(
        errors=errors,
        ber=100 * errors / 1280,
        exact=int(by == MSG.encode("ascii")),
        length=len(by),
        wrong_length=int(len(by) != 160),
        early=int(len(by) < 160),
        late=int(len(by) > 160),
    )


def test():
    with contextlib.redirect_stdout(io.StringIO()):
        for n, w in [(1, 32), (160, 64), (170, 64), (171, 68)]:
            s = (MSG * 2)[:n]
            frame = pipe.text_to_bin_image(s)
            assert frame.shape == (w, w) and pipe.bin_image_to_text(frame) == s
            assert not frame.ravel()[n * 24 :].any()
        A = pipe.text_to_bin_image(MSG)
        assert np.array_equal(A.ravel()[:3840], np.repeat(BITS, 3))
        assert readback(uncoded(A), False)["exact"]
        v = A.copy()
        v.flat[0] ^= 1
        assert readback(v, True)["exact"] and readback(v, False)["errors"] == 1
    return A


def run(job):
    item, mode = job
    name = item["image"]
    pilot = mode == "pilot"
    path = BASE / mode / "data" / name
    path.mkdir(parents=True, exist_ok=True)
    meta = path / "record.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        assert info["message"] == MSG and info["script"] == digest(Path(__file__).read_bytes())
        if len(load(path / "metrics.csv")) == info["rows"]:
            return "cached " + name
    t = clock()
    host, _ = inputs(item)
    A = test()
    with contextlib.redirect_stdout(io.StringIO()):
        a, j, trials = ctf5.optimize_alpha_ctf5(host, A * 255, 12, 42, True)
    assert len(trials) == 5
    info = dict(
        image=name,
        message=MSG,
        script=digest(Path(__file__).read_bytes()),
        alpha=a,
        J=j,
        trials=trials,
        source=digest(host.tobytes()),
    )
    rows = []
    for label, frame in [("A", A), ("B", uncoded(A))]:
        p = prepare(host, frame, False)
        coords = [x.pt for x in p.positions]
        assert coords
        if label == "A":
            ref = p
            info["coords"] = coords
        else:
            assert coords == info["coords"] and np.array_equal(ref.safe_des, p.safe_des)
            assert [k.pt for k in ref.safe_kp] == [k.pt for k in p.safe_kp]
        marked = p.render(a)
        desc = dict(
            ones=int(frame.sum()),
            psnr=cv2.PSNR(host, marked),
            ssim=float(pipe.ssim_func(host, marked, channel_axis=2)),
            sha=digest(marked.tobytes()),
        )
        info[label] = desc
        if pilot:
            with contextlib.redirect_stdout(io.StringIO()):
                im, _, pos, des, kp = pipe.embed_watermark(host, frame, a, 12, 42)
            assert np.array_equal(marked, im) and coords == [u.pt for u in pos]
        bits = []
        for attack, family, seed, fn in scenarios():
            if pilot and attack not in PILOT:
                continue
            got = apply(fn, marked, seed)
            b = pipe.extract_watermark(
                got,
                p.safe_des,
                p.safe_kp,
                a,
                p.positions,
                frame.shape,
                42,
                use_affine_correction=True,
            )
            if pilot:
                refb = pipe.extract_watermark(
                    apply(fn, im, seed),
                    des,
                    kp,
                    a,
                    pos,
                    frame.shape,
                    42,
                    use_affine_correction=True,
                )
                assert np.array_equal(b, refb)
            bits.append(np.packbits(b))
            for method in ("A", "C") if label == "A" else ("B",):
                rows.append(
                    dict(
                        image=name,
                        method=method,
                        alpha=a,
                        nroi=len(coords),
                        attack=attack,
                        family=family,
                        seed=seed,
                        received=digest(got.tobytes()),
                        packed_sha=digest(bits[-1].tobytes()),
                        **readback(b, method == "A"),
                    )
                )
        assert len(bits) == (10 if pilot else 288)
        assert digest(marked.tobytes()) == desc["sha"]
        np.savez_compressed(path / (label + ".npz"), bits=bits)
    writecsv(path / "metrics.csv", rows)
    writejson(meta, dict(**info, rows=len(rows), seconds=clock() - t))
    return [name, a, len(coords), len(rows), round(clock() - t, 1)]


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("pilot", "full")
    items = [i for i in manifest() if i["watermark"] == "cict"]
    assert len(items) == 30
    if mode == "pilot":
        items = [i for i in items if i["image"] in ["House", "kodim16"]]
    else:
        for n in ["House", "kodim16"]:
            obj = json.loads((BASE / "pilot" / "data" / n / "record.json").read_text())
            assert obj["rows"] == 30 and obj["script"] == digest(Path(__file__).read_bytes())
    test()
    poolrun(mode, run, [(i, mode) for i in items], 2 if mode == "pilot" else 12)

# Shared dependencies imported explicitly by the study workers.
__all__ = ["Path", "ROOT", "digest", "json", "load", "manifest", "np", "writecsv", "writejson"]
