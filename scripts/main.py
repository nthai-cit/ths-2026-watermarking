import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.watermark_pipeline import (
    main,
    optimize_alpha_bayesian,
)
if __name__ == "__main__":
    img_dir = 'data/host_images'
    wm_raw = 'data/watermark/cict.png'
    MODE = "image"
    text_input = "Hello World"
    alpha = 100
    N=12
    seed=42
    auto_optimize_alpha_global = False
    auto_optimize_alpha_per_image = True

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
            use_affine_correction=True,
            alpha_min=80,
            alpha_max=120,
            n_trials=5,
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
                use_affine_correction=True,
                alpha_min=85,
                alpha_max=120,
                n_trials=10,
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
        main(img_path, wm_raw, MODE, text_input, current_alpha, N, seed, use_affine_correction=True)

