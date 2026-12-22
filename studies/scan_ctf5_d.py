"""Exhaustive integer search, using the production CTF-5 evaluator unchanged.
Run this script once with --pilot, then with no arguments to finish the scan.
"""

from study_inputs import (
    manifest,
    inputs,
    ROOT,
    CODE,
    cv2,
    np,
    digest,
    ProcessPoolExecutor,
    json,
    csv,
    contextlib,
    io,
    clock,
    patch,
    argparse,
    platform,
    Path,
)
from concurrent.futures import as_completed
from models import ctf5, watermark_pipeline as pipe
import scipy
import pywt

BASE = ROOT / "outputs/ctf5_phase2"
REF = ROOT / "outputs/config_d_verification"
OUT = BASE / "scan"
JOBS = OUT / "pairs"
PILOT = {"1.1.08", "2.1.09", "kodim09"}
CONDS = ["clean", "jpeg70", "jpeg50", "saltpepper005", "rotate5", "center25"]
REFKEY = {
    0: "Original_No_Attack",
    1: "JPEG_Q70",
    2: "JPEG_Q50",
    4: "Rotate_5deg",
    5: "CenterCrop_25%",
}
ALPHAS = list(range(85, 121))


def read(f):
    with f.open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


def save(f, rows):
    with f.open("w", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def sha(p):
    return digest(p.read_bytes())


def run_one(job):
    item, ref, signature = job
    image, logo = item["image"], item["watermark"]
    name = "new_" + image + "_" + logo
    host, raw = inputs(item)
    assert host is not None and raw.shape == (64, 64)
    dest = JOBS / (name + ".json")
    if dest.exists():
        saved = json.loads(dest.read_text())
        if saved["signature"] == signature and len(saved["rows"]) == 36:
            return name, True
    original = pipe.extract_watermark
    assert (
        ctf5.pipe is pipe
        and Path(pipe.__file__).resolve() == CODE / "models/watermark_pipeline.py"
    )
    log = json.loads((REF / "trials" / (name + ".json")).read_text())
    expected = {r["attack"]: r for r in read(REF / "runs" / (name + ".csv"))}
    chosen = int(float(ref["alpha"]))
    rows = []
    details = []
    captures = []

    def capture(img, *args, **kwargs):
        result = original(img, *args, **kwargs)
        assert result.shape == (64, 64)
        captures.append((img, result))
        return result

    def sweep(evaluate):
        all_scores = []
        for alpha in ALPHAS:
            captures.clear()
            t = clock()
            met = evaluate(alpha)
            seconds = clock() - t
            assert list(met["conditions"]) == CONDS and len(captures) == 6
            assert met["roi_count"] == int(ref["nroi"])
            clean = captures[0][0]
            key = dict(image=image, watermark=logo, alpha=alpha)
            ssim = float(pipe.ssim_func(host, clean, channel_axis=2))
            psnr = met["conditions"]["clean"]["psnr"]
            marked = digest(clean.tobytes())
            if alpha == chosen:
                assert (
                    marked == ref["marked_sha256"]
                    and ssim == float(ref["ssim"])
                    and psnr == float(ref["psnr"])
                )
            for i, (got, bits) in enumerate(captures):
                c = met["conditions"][CONDS[i]]
                err = int(np.count_nonzero(bits != (raw > 127)))
                assert c["ber"] == err / 4096
                bh = digest(bits.tobytes())
                if alpha == chosen and i in REFKEY:
                    assert expected[REFKEY[i]]["bits_sha256"] == bh, (name, alpha, CONDS[i])
                details.append(
                    dict(
                        **key,
                        condition=CONDS[i],
                        **c,
                        errors=err,
                        received_sha256=digest(got.tobytes()),
                        bits_sha256=bh,
                    )
                )
            m = met["means"]
            p1 = 0.05 * max(0, 38 - m["psnr"])
            p2 = 3 * max(0, 0.90 - m["nc"])
            assert (
                abs(
                    met["J"]
                    - (
                        0.5 * np.clip(m["psnr"] / 50, 0, 1)
                        + 0.5 * np.clip(m["nc"], 0, 1)
                        - 0.2 * m["ber"]
                        - p1
                        - p2
                    )
                )
                < 1e-12
            )
            rows.append(
                dict(
                    **key,
                    nroi=met["roi_count"],
                    J=met["J"],
                    clean_psnr=psnr,
                    clean_ssim=ssim,
                    clean_nc=met["conditions"]["clean"]["nc"],
                    clean_ber=met["conditions"]["clean"]["ber"],
                    psnr=m["psnr"],
                    nc=m["nc"],
                    ber=m["ber"],
                    attack_ber=float(np.mean([met["conditions"][c]["ber"] for c in CONDS[1:]])),
                    penalty_psnr=p1,
                    penalty_nc=p2,
                    marked_sha256=marked,
                    scan_s=seconds,
                )
            )
            all_scores.append(dict(alpha=alpha, **met))
        return max(all_scores, key=lambda r: r["J"]), all_scores

    start = clock()
    with (
        contextlib.redirect_stdout(io.StringIO()),
        patch.object(pipe, "extract_watermark", capture),
        patch.object(ctf5, "search", sweep),
    ):
        best, jstar, all_scores = ctf5.optimize_alpha_ctf5(host, raw, 12, 42, True)
    byalpha = {s["alpha"]: {k: v for k, v in s.items() if k != "alpha"} for s in all_scores}
    winner, trials = ctf5.search(lambda a: byalpha[a])
    assert (
        len(trials) == len(log) == 5
        and winner["alpha"] == chosen
        and winner["J"] == float(ref["J"])
    )
    checks = []
    for i, (trial, old) in enumerate(zip(trials, log), 1):
        assert trial == old, (name, i, trial, old)
        checks.append(
            dict(
                image=image,
                watermark=logo,
                trial=i,
                phase=trial["phase"],
                alpha=trial["alpha"],
                J_scan=trial["J"],
                J_saved=old["J"],
                full_record_match=1,
            )
        )
    assert len(details) == 216 and len(rows) == 36 and jstar >= winner["J"]
    out = dict(
        signature=signature,
        seconds=clock() - start,
        best=best,
        ctf=chosen,
        Jstar=jstar,
        rows=rows,
        details=details,
        checks=checks,
    )
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(out, allow_nan=False), encoding="utf8")
    tmp.replace(dest)
    return name, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert __debug__ and ctf5.NOISE_SEED == 20261218
    JOBS.mkdir(parents=True, exist_ok=True)
    pre = json.loads((BASE / "preflight.json").read_text())
    for path, h in pre["source_sha256"].items():
        assert sha(ROOT / path) == h, path
    for filename, h in pre["logs_sha256"].items():
        assert sha(REF / "trials" / filename) == h
    assert sha(REF / "quality.csv") == pre["quality_sha256"]
    refs = {(r["image"], r["watermark"]): r for r in read(REF / "quality.csv")}
    env = dict(
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        pywt=pywt.__version__,
        protocol_sha256=sha(BASE / "protocol.json"),
        preflight_sha256=sha(BASE / "preflight.json"),
        script_sha256=sha(Path(__file__)),
        source_sha256=pre["source_sha256"],
    )
    sig = digest(json.dumps(env, sort_keys=True).encode())
    jobs = [
        (m, refs[m["image"], m["watermark"]], sig)
        for m in manifest()
        if not args.pilot or m["image"] in PILOT
    ]
    assert len(jobs) == (6 if args.pilot else 60)
    t = clock()
    names = []
    reused = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(run_one, j) for j in jobs]):
            name, cached = f.result()
            names.append(name)
            reused += int(cached)
            if args.pilot or len(names) % 5 == 0:
                print(
                    len(names), name, "reused", reused, round(clock() - t, 1), "s", flush=True
                )
    d = [json.loads((JOBS / (name + ".json")).read_text()) for name in sorted(names)]
    for k, filename in [
        ("rows", "surface"),
        ("details", "condition_scores"),
        ("checks", "trace_checks"),
    ]:
        data = [r for pair in d for r in pair[k]]
        save(OUT / (("pilot_" if args.pilot else "") + filename + ".csv"), data)
    env.update(
        seconds=clock() - t,
        workers=args.workers,
        n_pairs=len(d),
        reused=reused,
        matched_winner_images=len(d),
        matched_winner_bitstreams=len(d) * len(REFKEY),
        matched_trials=5 * len(d),
    )
    (OUT / ("pilot_environment.json" if args.pilot else "environment.json")).write_text(
        json.dumps(env, indent=2)
    )
    print(
        "Verified",
        len(d) * 5,
        "CTF-5 queries;",
        len(d) * 36,
        "alpha values;",
        len(d) * 216,
        "decodes.",
    )


if __name__ == "__main__":
    main()
