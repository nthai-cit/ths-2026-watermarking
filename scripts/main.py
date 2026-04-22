import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.watermark_pipeline import (
    main,
    optimize_alpha_bayesian,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run robust watermarking experiments on host images."
    )
    parser.add_argument("--img-dir", default="data/host_images", help="Directory containing host images.")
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
    parser.add_argument("--text-input", default="Hello World", help="Watermark text when mode=text.")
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
        help="Enable/disable per-image Bayesian optimization for alpha.",
    )
    parser.add_argument(
        "--use-affine-correction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable affine correction in extraction.",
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
        help="Number of BO trials in per-image optimization.",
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

    for img_path in all_img_paths:
        img_file = os.path.basename(img_path)
        current_alpha = global_alpha

        if auto_optimize_alpha_per_image:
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
            print(f"[*] Per-image BO for {img_file}: alpha={current_alpha} (score={best_score:.4f})")

        print(f"Processing: {img_file}")
        main(img_path, wm_raw, MODE, text_input, current_alpha, N, seed, use_affine_correction=use_affine_correction)

