"""Run the file-based image or text demo with per-host strength selection."""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.ctf5 import NOISE_SEED, optimize_alpha_ctf5
from models.watermark_pipeline import (
    BENCHMARK_NOISE_SEED,
    main,
    optimize_alpha_bayesian,
    text_to_bin_image,
)


def build_parser():
    """Define the default configuration D workflow and optional comparison modes."""
    parser = argparse.ArgumentParser(
        description="Run robust watermarking experiments on host images."
    )
    parser.add_argument(
        "--img-dir", default="data/host_images", help="Directory containing host images."
    )
    parser.add_argument(
        "--wm-raw",
        default="data/watermark/cict.png",
        help="Path to watermark image when mode=image.",
    )
    parser.add_argument(
        "--mode",
        default="image",
        choices=["image", "text"],
        help="Watermark mode: image or text.",
    )
    parser.add_argument(
        "--text-input", default="Hello World", help="Watermark text when mode=text."
    )
    parser.add_argument("--alpha", type=int, default=100, help="Base embedding strength.")
    parser.add_argument("--n", type=int, default=12, help="Number of selected ROIs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--auto-optimize-alpha-global",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable/disable global Bayesian optimization for alpha.",
    )
    parser.add_argument(
        "--auto-optimize-alpha-per-image",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable per-image strength selection (default: enabled).",
    )
    parser.add_argument(
        "--alpha-method",
        choices=("ctf5", "bo"),
        default="ctf5",
        help="Per-image search: CTF-5 (default) or legacy Bayesian optimization.",
    )
    parser.add_argument(
        "--use-affine-correction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Adaptive Affine with IRLS and QIM confidence (default: enabled).",
    )
    parser.add_argument(
        "--global-bo-trials",
        type=int,
        default=5,
        help="Number of BO trials in global optimization.",
    )
    parser.add_argument(
        "--per-image-bo-trials",
        type=int,
        default=10,
        help="Number of trials for --alpha-method bo only.",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    img_dir = args.img_dir
    wm_raw = args.wm_raw
    MODE = args.mode
    text_input = args.text_input
    alpha = args.alpha
    N = args.n
    seed = args.seed
    auto_optimize_alpha_global = args.auto_optimize_alpha_global
    auto_optimize_alpha_per_image = args.auto_optimize_alpha_per_image
    use_affine_correction = args.use_affine_correction

    if not os.path.isdir(img_dir):
        print(f"[!] Input directory not found: {img_dir}")
        raise SystemExit(1)

    if MODE == "image" and not os.path.isfile(wm_raw):
        print(f"[!] Watermark image not found: {wm_raw}")
        raise SystemExit(1)

    all_img_paths = sorted(
        [
            os.path.join(img_dir, img_file)
            for img_file in os.listdir(img_dir)
            if os.path.isfile(os.path.join(img_dir, img_file))
        ]
    )

    if len(all_img_paths) == 0:
        print("[!] No input images found in the directory.")
        raise SystemExit(0)

    global_alpha = alpha
    if auto_optimize_alpha_global and auto_optimize_alpha_per_image:
        parser.error(
            "Use --no-auto-optimize-alpha-per-image with --auto-optimize-alpha-global."
        )
    if N < 1:
        parser.error("--n must be positive.")
    if auto_optimize_alpha_global:
        calib_paths = all_img_paths[: min(5, len(all_img_paths))]
        best_alpha, best_score, _ = optimize_alpha_bayesian(
            host_paths=calib_paths,
            wm_raw_path=wm_raw,
            MODE=MODE,
            text_input=text_input,
            N=N,
            seed=seed,
            use_affine_correction=use_affine_correction,
            alpha_min=80,
            alpha_max=120,
            n_trials=args.global_bo_trials,
            psnr_min=35,
            ssim_min=None,
            nc_min=0.88,
            weight_psnr=0.45,
            weight_nc=0.55,
            weight_ber=0.20,
            random_seed=seed,
        )
        global_alpha = int(round(best_alpha))
        print(f"[*] Global BO selected alpha={global_alpha} (score={best_score:.4f})")

    use_ctf5 = auto_optimize_alpha_per_image and args.alpha_method == "ctf5"
    if use_ctf5:
        payload = (
            text_to_bin_image(text_input) * 255
            if MODE == "text"
            else cv2.imread(wm_raw, cv2.IMREAD_GRAYSCALE)
        )
        if payload is None:
            parser.error(f"Cannot decode watermark: {wm_raw}")

    failures = 0
    for img_path in all_img_paths:
        img_file = os.path.basename(img_path)
        current_alpha = global_alpha

        if use_ctf5:
            host = cv2.imread(img_path)
            trace = Path("results") / Path(img_path).stem / "ctf5.json"
            trace.parent.mkdir(parents=True, exist_ok=True)
            record = dict(
                host=img_file,
                mode=MODE,
                watermark=wm_raw if MODE == "image" else None,
                seed=seed,
                N=N,
                affine=use_affine_correction,
                inner_ratio=0,
                noise_seed=NOISE_SEED,
                method="ctf5",
                codec="D",
                evaluation_noise_seed=BENCHMARK_NOISE_SEED,
                permutation="seed + ROI rank",
                alignment="adaptive" if use_affine_correction else "off",
            )
            try:
                if host is None:
                    raise ValueError(f"Cannot decode host: {img_file}")
                current_alpha, best_score, trials = optimize_alpha_ctf5(
                    host, payload, N, seed, use_affine_correction
                )
            except ValueError as exc:
                trace.write_text(
                    json.dumps(dict(record, error=str(exc)), indent=2), encoding="utf-8"
                )
                print(f"[!] Skipping {img_file}: {exc}")
                failures += 1
                continue
            record.update(alpha=current_alpha, J=best_score, trials=trials)
            trace.write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(f"\n[*] CTF-5 for {img_file}: alpha={current_alpha} (score={best_score:.6f})")
        elif auto_optimize_alpha_per_image:
            best_alpha, best_score, _ = optimize_alpha_bayesian(
                host_paths=[img_path],
                wm_raw_path=wm_raw,
                MODE=MODE,
                text_input=text_input,
                N=N,
                seed=seed,
                use_affine_correction=use_affine_correction,
                alpha_min=85,
                alpha_max=120,
                n_trials=args.per_image_bo_trials,
                psnr_min=38,
                ssim_min=None,
                nc_min=0.90,
                weight_psnr=0.50,
                weight_nc=0.50,
                weight_ber=0.20,
                random_seed=seed,
            )
            current_alpha = int(round(best_alpha))
            print(
                f"[*] Per-image BO for {img_file}: alpha={current_alpha} (score={best_score:.4f})"
            )

        print(f"Processing: {img_file}")
        main(
            img_path,
            wm_raw,
            MODE,
            text_input,
            current_alpha,
            N,
            seed,
            use_affine_correction=use_affine_correction,
        )
    if failures:
        raise SystemExit(
            f"CTF-5 failed for {failures} input(s). See the corresponding ctf5.json files."
        )
