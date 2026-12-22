"""Run one image and logo pair without reading any archived scores or selected strengths."""

import hashlib
import json

import cv2
import numpy as np

from models import ctf5
from models import watermark_pipeline as codec


def save_png(path, image):
    """Use Python paths for output so folder names can contain Unicode characters."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(encoded.tobytes())


def conditions(marked, noise_seed):
    """Generate the four example inputs, preserving the caller's random state."""
    state = np.random.get_state()
    try:
        np.random.seed(noise_seed)
        noisy = codec.attack_salt_pepper(marked, 0.05)
    finally:
        np.random.set_state(state)
    return {
        "Original_No_Attack": marked,
        "JPEG_Q70": codec.attack_jpeg(marked, 70),
        "SaltPepper_0.05": noisy,
        "Rotate_5deg": codec.attack_rotation(marked, 5),
    }


def run_pair(host_path, logo_path, config, output):
    """Select the strength, embed the logo and record the decoded bit fingerprints."""
    cv2.setNumThreads(1)
    host = cv2.imdecode(np.frombuffer(host_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    raw = cv2.imdecode(np.frombuffer(logo_path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if host is None or raw is None or raw.shape != (config["watermark_side"],) * 2:
        raise ValueError("Unreadable host or unexpected logo dimensions.")
    target = (raw > 127).astype(np.uint8)
    limit = config["max_regions"]
    seed = config["seed"]
    align = config["use_affine_correction"]
    alpha, _, trials = ctf5.optimize_alpha_ctf5(host, raw, limit, seed, align)
    marked, _, positions, descriptors, keypoints = codec.embed_watermark(
        host, target, alpha, limit, seed, inner_ratio=config["inner_ratio"]
    )

    output.mkdir()
    (output / "trials.json").write_text(json.dumps(trials, indent=2) + "\n", encoding="utf-8")
    save_png(output / "marked.png", marked)
    decoded = {}
    for name, image in conditions(marked, config["evaluation_noise_seed"]).items():
        # Logo pixels are used for scoring only. The decoder receives the payload shape.
        bits = codec.extract_watermark(
            image,
            descriptors,
            keypoints,
            alpha,
            positions,
            target.shape,
            seed,
            use_affine_correction=align,
            inner_ratio=config["inner_ratio"],
        )
        decoded[name] = {
            "errors": int(np.count_nonzero(bits != target)),
            "bits_sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
        }
        save_png(output / f"recovered_{name}.png", 255 * bits)

    psnr = cv2.PSNR(host, marked)
    ssim = float(codec.ssim_func(host, marked, channel_axis=2))
    print(
        f"{logo_path.stem.upper()}  alpha={alpha}  regions={len(positions)}  "
        f"PSNR={psnr:.4f} dB  SSIM={ssim:.4f}"
    )
    return {
        "alpha": alpha,
        "roi_count": len(positions),
        "steps": [trial["alpha"] for trial in trials],
        "objective": [trial["J"] for trial in trials],
        "psnr_db": psnr,
        "ssim": ssim,
        "marked_sha256": hashlib.sha256(marked.tobytes()).hexdigest(),
        "decoded": decoded,
    }
