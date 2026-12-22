"""Generate the primary study from the input images without using saved alpha values."""

from study_inputs import (
    SEEDS,
    ROOT,
    catalog,
    ctf5,
    cv2,
    digest,
    inputs,
    json,
    manifest,
    np,
    pipe,
    save,
    ProcessPoolExecutor,
    os,
)
from scripts.main import build_parser

OUT = ROOT / "outputs/fresh_main"


def measure(item):
    """Select alpha independently and retain a record for each noise realization."""
    args = build_parser().parse_args([])
    assert args.n == 12 and args.seed == 42 and args.alpha_method == "ctf5"
    assert args.use_affine_correction and args.auto_optimize_alpha_per_image
    host, raw = inputs(item)
    wm = (raw > 127).astype(np.uint8)
    alpha, objective, trials = ctf5.optimize_alpha_ctf5(host, raw, args.n, args.seed, True)
    marked, _, positions, des, kp = pipe.embed_watermark(host, wm, alpha, args.n, args.seed, 0)
    name, logo = item["image"], item["watermark"]
    stem = f"new_{name}_{logo}"
    rows = []
    for spec, transform in catalog():
        for seed in SEEDS if spec["nseeds"] == 5 else [0]:
            if seed:
                np.random.seed(seed)
            received = transform(marked)
            bits = pipe.extract_watermark(
                received,
                des,
                kp,
                alpha,
                positions,
                wm.shape,
                args.seed,
                use_affine_correction=True,
                inner_ratio=0,
            )
            errors = int(np.count_nonzero(bits != wm))
            norm = np.sqrt(float(wm.sum()) * float(bits.sum()))
            rows.append(
                dict(
                    image=name,
                    watermark=logo,
                    attack=spec["attack"],
                    family=spec["family"],
                    seed=seed,
                    alpha=alpha,
                    errors=errors,
                    ber=errors / wm.size,
                    nc=float(np.sum(wm * bits) / (norm + 1e-12)),
                    bits_sha256=digest(bits.tobytes()),
                )
            )
    assert len(rows) == 288
    save(OUT / "runs" / f"{stem}.csv", rows)
    (OUT / "trials" / f"{stem}.json").write_text(json.dumps(trials, indent=2))
    return dict(
        image=name,
        watermark=logo,
        alpha=alpha,
        J=objective,
        nroi=len(positions),
        psnr=cv2.PSNR(host, marked),
        ssim=float(pipe.ssim_func(host, marked, channel_axis=2)),
        marked_sha256=digest(marked.tobytes()),
    )


if __name__ == "__main__":
    # Write into a separate directory so the archived comparison target remains immutable.
    (OUT / "trials").mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(int(os.environ["WM_WORKERS"])) as workers:
        for row in workers.map(measure, manifest()):
            rows.append(row)
            save(OUT / "quality.csv", rows)
            print(len(rows), row["image"], row["watermark"], flush=True)
