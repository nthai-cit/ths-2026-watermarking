"""Deterministic per-image strength selection using the production codec."""

import math

import cv2
import numpy as np

from . import watermark_pipeline as pipe


NOISE_SEED = 20261218


class NoValidROI(ValueError):
    """Embedding is impossible for this host and payload."""


def search(evaluate):
    """Return the best trial and the five trials in evaluation order."""
    trials = []

    def ask(alpha, phase):
        metrics = evaluate(alpha)
        if not math.isfinite(metrics["J"]):
            raise ValueError(f"Non-finite CTF-5 objective at alpha={alpha}")
        trials.append(dict(alpha=alpha, phase=phase, **metrics))

    for alpha in (85, 102, 120):
        ask(alpha, "coarse")
    peak = max(trials, key=lambda t: t["J"])["alpha"]
    if peak == 85:
        fine = (94, 89)
    elif peak == 120:
        fine = (111, 116)
    elif trials[0]["J"] >= trials[2]["J"]:
        fine = (94, 111)
    else:
        fine = (111, 94)
    for alpha in fine:
        ask(alpha, "fine")
    # max preserves the first occurrence on ties, also for the coarse pass.
    return max(trials, key=lambda t: t["J"]), trials


def objective(psnr, nc, ber):
    """Combine mean quality and recovery scores across the six selection conditions."""
    penalty = 0.05 * max(0, 38 - psnr) + 3 * max(0, 0.90 - nc)
    return float(0.5 * np.clip(psnr / 50, 0, 1) + 0.5 * np.clip(nc, 0, 1) - 0.2 * ber - penalty)


def optimize_alpha_ctf5(host, wm_raw, N=12, seed=42, use_affine_correction=True):
    """Use a BGR host and 8-bit grayscale payload, as in watermark_pipeline.main.

    Use separate processes for parallel searches. The legacy codec and attack
    functions use NumPy's global RNG. Restore the caller's state on any exit.
    """
    if host is None or wm_raw is None or N < 1:
        raise ValueError("CTF-5 requires readable inputs and N >= 1")
    padded, (h, w) = pipe.pad_watermark(wm_raw, color=255)
    wm = (padded > 127).astype(np.uint8)
    target = wm[:h, :w]

    def evaluate(alpha):
        marked = plan.render(alpha)
        # Same corruption for all five candidates, independent of the key.
        np.random.seed(NOISE_SEED)
        inputs = {
            "clean": marked,
            "jpeg70": pipe.attack_jpeg(marked, 70),
            "jpeg50": pipe.attack_jpeg(marked, 50),
            "saltpepper005": pipe.attack_salt_pepper(marked, 0.05),
            "rotate5": pipe.attack_rotation(marked, 5),
            "center25": pipe.attack_center_cropping(marked, 25),
        }
        measurements = {}
        for name, image in inputs.items():
            recovered = pipe.extract_watermark(
                image,
                plan.safe_des,
                plan.safe_kp,
                alpha,
                plan.positions,
                wm.shape,
                seed,
                use_affine_correction=use_affine_correction,
            )[:h, :w]
            # Match evaluate() without computing unused SSIM for each trial.
            norm = np.sqrt(float(target.sum()) * float(recovered.sum()))
            measurements[name] = dict(
                psnr=cv2.PSNR(host, image),
                nc=float(np.sum(target * recovered) / (norm + 1e-12)),
                ber=float(np.mean(target != recovered)),
            )
        means = {
            k: float(np.mean([r[k] for r in measurements.values()]))
            for k in ("psnr", "nc", "ber")
        }
        return dict(
            J=objective(**means),
            roi_count=len(plan.positions),
            means=means,
            conditions=measurements,
        )

    state = np.random.get_state()
    try:
        plan = pipe.prepare_embedding(host, wm, N, seed)
        if not plan.positions:
            raise NoValidROI("No valid ROI for this host and watermark")
        best, trials = search(evaluate)
        return best["alpha"], best["J"], trials
    finally:
        np.random.set_state(state)
