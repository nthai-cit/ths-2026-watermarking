"""Region selection, transform coding, semi-blind recovery and demo evaluation."""

from typing import NamedTuple

import cv2
import numpy as np
import pywt
import os
import importlib
from scipy.fftpack import dct, idct
from skimage.metrics import structural_similarity as ssim_func
import pandas as pd

from . import adaptive_affine

# Preserve the public alignment API used by earlier callers and regression tests.
from .adaptive_affine import (  # noqa: F401
    AFFINE_SCALE_EPS,
    MIN_AFFINE_INLIERS,
    MIN_AFFINE_INLIER_RATIO,
    MIN_AFFINE_MATCHES,
    MIN_AFFINE_UNIQUE_POINTS,
    valid_affine_alignment,
)


# Spatial and payload permutations
def redistribute_block(block, undo=False):
    m = block.shape[0]
    B = np.zeros_like(block)
    for i in range(1, m + 1):
        for j in range(1, m + 1):
            # Positions use one-based residues. A zero residue indexes the last element.
            new_i = (2 * i - 1) % (m + 1)
            new_j = (2 * j - 1) % (m + 1)
            if not undo:
                B[new_i - 1, new_j - 1] = block[i - 1, j - 1]
            else:
                B[i - 1, j - 1] = block[new_i - 1, new_j - 1]
    return B


def _roi_order(length, seed, rank):
    """Local RNG reproduces the original shuffle without resetting attack noise."""
    return np.random.RandomState((int(seed) + rank) % (2**32)).permutation(length)


def scramble_watermark(wm_bin, seed):
    """Shuffle watermark bit positions using a deterministic seed."""
    flat_wm = wm_bin.flatten()
    indices = _roi_order(len(flat_wm), seed, 0)
    scrambled_wm = flat_wm[indices]
    return scrambled_wm, indices


def unscramble_watermark(scrambled_wm, indices, shape):
    """Restore bit positions back to the original image shape."""
    unscrambled = np.zeros_like(scrambled_wm)
    unscrambled[indices] = scrambled_wm
    return unscrambled.reshape(shape)


# Transform and region geometry


def apply_dct2(block):
    return dct(dct(block.T, norm="ortho").T, norm="ortho")


def apply_idct2(block):
    return idct(idct(block.T, norm="ortho").T, norm="ortho")


def calculate_entropy(roi):
    """Compute Shannon entropy for an image region."""

    # Each uint8 value maps one-to-one to the original 256 histogram bins.
    marg = (
        np.bincount(roi.ravel(), minlength=256)
        if roi.dtype == np.uint8
        else np.histogram(roi, bins=256, range=(0, 255))[0]
    )
    marg = marg / np.sum(marg)
    marg = marg[marg > 0]  # Zero-probability bins contribute nothing to entropy.
    return -np.sum(marg * np.log2(marg))


# Zero-based coordinates within each 4 x 4 DCT block.
COEFF_POS = [(1, 1)]

JPEG_GRID_SIZE = 8
SIFT_RATIO_TEST = 0.75
BENCHMARK_NOISE_SEED = 1001


def filter_keypoints_in_annulus(kp, des, cx, cy, inner_radius, safe_radius):
    """Keep matched keypoints and descriptors strictly between the radial bounds."""
    if kp is None or des is None or len(kp) == 0 or len(des) == 0:
        return [], np.array([])

    safe_kp = []
    safe_des = []
    for i, p in enumerate(kp):
        dist = np.sqrt((p.pt[0] - cx) ** 2 + (p.pt[1] - cy) ** 2)
        if inner_radius < dist < safe_radius:
            safe_kp.append(p)
            safe_des.append(des[i])

    if len(safe_des) == 0:
        return safe_kp, np.array([])
    return safe_kp, np.array(safe_des)


def align_roi_center_to_jpeg_grid(x, y, half_s, img_w, img_h, grid=JPEG_GRID_SIZE):
    """Align ROI center so its top-left corner lies on an 8x8 JPEG grid."""
    roi_size = 2 * half_s
    if roi_size <= 0 or roi_size > img_w or roi_size > img_h:
        return None

    min_x0, max_x0 = 0, img_w - roi_size
    min_y0, max_y0 = 0, img_h - roi_size

    def nearest_grid_anchor(value, min_v, max_v):
        low = int(np.ceil(min_v / grid) * grid)
        high = int(np.floor(max_v / grid) * grid)
        if low <= high:
            aligned = int(np.round(value / grid) * grid)
            if aligned < low:
                aligned = low
            elif aligned > high:
                aligned = high
            return aligned
        return int(np.clip(value, min_v, max_v))

    x0 = nearest_grid_anchor(x - half_s, min_x0, max_x0)
    y0 = nearest_grid_anchor(y - half_s, min_y0, max_y0)
    x1 = x0 + roi_size
    y1 = y0 + roi_size

    cx = x0 + half_s
    cy = y0 + half_s
    return cx, cy, x0, y0, x1, y1


# Embedding
# The block permutation is separable. Keep the same zero residue (-1 index)
# as redistribute_block, including when undoing the permutation.
_PERM = np.array([((2 * i - 1) % 5 - 1) % 4 for i in range(1, 5)])
_UNPERM = np.argsort(_PERM)


def _block_view(band):
    h, w = band.shape
    return band.reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3)


def _block_dct(hl, lh, count):
    """Row-major blocks, HL then LH, preserving the scalar bit order."""
    rows, cols = np.divmod(np.arange(count), hl.shape[1] // 4)
    blocks = np.stack([_block_view(b)[rows, cols] for b in (hl, lh)], axis=1)
    blocks = blocks.reshape(-1, 4, 4)[:, _UNPERM, :][:, :, _UNPERM]
    return dct(dct(blocks, axis=1, norm="ortho"), axis=2, norm="ortho")


def _put_blocks(hl, lh, coeffs):
    blocks = idct(idct(coeffs, axis=1, norm="ortho"), axis=2, norm="ortho")
    blocks = blocks[:, _PERM, :][:, :, _PERM]
    rows, cols = np.divmod(np.arange(len(blocks) // 2), hl.shape[1] // 4)
    # Leave unused blocks untouched. Never mutate the cached bands.
    hl, lh = hl.copy(), lh.copy()
    _block_view(hl)[rows, cols] = blocks[0::2]
    _block_view(lh)[rows, cols] = blocks[1::2]
    return hl, lh


def _carrier_indices(length):
    """Index only the occupied coefficients, including a partial last block."""
    block, slot = np.divmod(np.arange(length), len(COEFF_POS))
    row, col = np.asarray(COEFF_POS)[slot].T
    return block, row, col


def _quantize(values, bits, alpha):
    """Select the nearest QIM reconstruction level for each target bit."""
    base = 2 * np.floor(np.ceil(values / alpha) / 2) * alpha
    q1 = np.where(bits == 1, base + 0.5 * alpha, base - 0.5 * alpha)
    q2 = np.where(bits == 1, base - 1.5 * alpha, base + 1.5 * alpha)
    return np.where(np.abs(values - q2) < np.abs(values - q1), q2, q1)


def _soft_votes(values, alpha):
    """Weight the sign of each decision by its distance from a quantizer boundary."""
    scaled = values / alpha
    hard = np.ceil(scaled) % 2
    distance = np.abs(values - np.round(scaled) * alpha) / alpha
    p = np.clip(0.5 + distance, 0.500001, 0.999999)
    return (2 * hard - 1) * np.log(p / (1 - p))


def _roi_layout(length):
    count = int(np.ceil(length / (2 * len(COEFF_POS))))
    return count, max(int(np.ceil(np.sqrt(count))) * 4, 32)


class EmbeddingPlan(NamedTuple):
    """Host-specific state shared only across alpha trials for one payload."""

    host: np.ndarray
    channels: tuple
    roi_bits: tuple
    carriers: tuple
    regions: list
    selected_des: np.ndarray
    positions: list
    safe_des: np.ndarray
    safe_kp: list

    def render(self, alpha):
        """Render one candidate without modifying the cached transform coefficients."""
        if not self.regions:
            return self.host
        y, cr, cb = self.channels
        y = y.copy()
        for bits, (region, ca, lh, hl, hh, source) in zip(self.roi_bits, self.regions):
            coeffs = source.copy()
            coeffs[self.carriers] = _quantize(source[self.carriers], bits, alpha)
            new_hl, new_lh = _put_blocks(hl, lh, coeffs)
            roi = pywt.iswt2([(ca, (new_lh, new_hl, hh))], "haar")
            y[region] = np.round(roi).clip(0, 255)
        return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)


def embed_watermark(host_bgr, wm_bin, alpha=20.0, N=16, seed=42, inner_ratio=0):
    """Embed a binary array. The configuration D entry point explicitly passes N=12."""
    plan = prepare_embedding(host_bgr, wm_bin, N, seed, inner_ratio)
    return plan.render(alpha), plan.selected_des, plan.positions, plan.safe_des, plan.safe_kp


def prepare_embedding(host_bgr, wm_bin, N=16, seed=42, inner_ratio=0):
    """Find disjoint ROIs and transform the unmodified host once."""
    h_img, w_img = host_bgr.shape[:2]
    cx, cy = w_img // 2, h_img // 2

    embed_length = wm_bin.size

    num_blocks_needed, roi_side = _roi_layout(embed_length)
    half_s = roi_side // 2
    # The outer radius reserves half the ROI side and a ten-pixel margin.
    safe_radius = min(cx, cy) - half_s - 10
    # Configuration D sets inner_ratio to zero. Only the exact center fails the lower bound.
    inner_radius = min(cx, cy) * inner_ratio

    Y, Cr, Cb = cv2.split(cv2.cvtColor(host_bgr, cv2.COLOR_BGR2YCrCb))
    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(Y, None)

    if kp is None or len(kp) == 0:
        print("[!] No SIFT keypoints were detected.")
        kp = []
    # Keep the full set of reference features for registration before ranking the regions.
    candidate_indices = []
    for i, p in enumerate(kp):
        dist = np.sqrt((p.pt[0] - cx) ** 2 + (p.pt[1] - cy) ** 2)
        if inner_radius < dist < safe_radius:
            candidate_indices.append(i)

    safe_kp_orig = [kp[i] for i in candidate_indices]
    safe_des_orig = des[candidate_indices] if len(candidate_indices) > 0 else np.array([])

    # Rank candidate regions by luminance entropy.
    scored_candidates = []
    entropy_by_origin = {}
    for idx in candidate_indices:
        p = kp[idx]
        x, y = int(round(p.pt[0])), int(round(p.pt[1]))
        aligned = align_roi_center_to_jpeg_grid(x, y, half_s, w_img, h_img)
        if aligned is None:
            continue
        ax, ay, x0, y0, x1, y1 = aligned

        roi_test = Y[y0:y1, x0:x1]

        if roi_test.shape[0] == roi_side and roi_test.shape[1] == roi_side:
            if (x0, y0) not in entropy_by_origin:
                entropy_by_origin[x0, y0] = calculate_entropy(roi_test)
            entropy_val = entropy_by_origin[x0, y0]
            scored_candidates.append((idx, entropy_val, ax, ay, x0, y0, x1, y1))

    scored_candidates = sorted(scored_candidates, key=lambda x: x[1], reverse=True)

    # Accept disjoint regions in descending order of entropy.
    selected_kp = []
    selected_des_list = []

    target_roi = max(int(N), 1)

    for idx, entropy, cand_x, cand_y, x0, y0, x1, y1 in scored_candidates:
        if len(selected_kp) >= target_roi:
            break

        is_overlapping = False
        for accepted_p in selected_kp:
            acc_x, acc_y = accepted_p.pt
            # Test overlap in the aligned image coordinates.
            if abs(cand_x - acc_x) < roi_side and abs(cand_y - acc_y) < roi_side:
                is_overlapping = True
                break

        if not is_overlapping:
            kp_src = kp[idx]
            aligned_kp = cv2.KeyPoint(
                float(cand_x),
                float(cand_y),
                kp_src.size,
                kp_src.angle,
                kp_src.response,
                kp_src.octave,
                kp_src.class_id,
            )
            selected_kp.append(aligned_kp)
            selected_des_list.append(des[idx])

    print(f"[*] Found {len(selected_kp)} entropy-optimized ROIs (target N={target_roi}).")

    if len(selected_kp) == 0:
        print("[!] Warning: no valid ROI remained after entropy filtering.")
    selected_des = np.array(selected_des_list)

    regions = []
    for p in selected_kp:
        x, y = map(int, p.pt)
        _, _, x0, y0, x1, y1 = align_roi_center_to_jpeg_grid(x, y, half_s, w_img, h_img)
        region = np.s_[y0:y1, x0:x1]
        ca, (lh, hl, hh) = pywt.swt2(Y[region].astype(np.float64), "haar", level=1)[0]
        regions.append((region, ca, lh, hl, hh, _block_dct(hl, lh, num_blocks_needed)))
    flat = wm_bin.ravel()
    roi_bits = tuple(flat[_roi_order(embed_length, seed, i)] for i in range(len(regions)))
    return EmbeddingPlan(
        host_bgr,
        (Y, Cr, Cb),
        roi_bits,
        _carrier_indices(embed_length),
        regions,
        selected_des,
        selected_kp,
        safe_des_orig,
        safe_kp_orig,
    )


# Registration, coefficient recovery and bit decisions
def _registration_candidates(image, descriptors, keypoints, half_s, inner_ratio):
    """Find matches once for both geometric models."""
    if (
        descriptors is None
        or keypoints is None
        or len(descriptors) < MIN_AFFINE_MATCHES
        or len(keypoints) < MIN_AFFINE_MATCHES
    ):
        return None, None
    h, w = image.shape[:2]
    luminance = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0].copy()
    kp, des = cv2.SIFT_create().detectAndCompute(luminance, None)
    radius = min(w / 2, h / 2)
    kp, des = filter_keypoints_in_annulus(
        kp, des, w / 2, h / 2, radius * inner_ratio, radius - half_s - 10
    )
    if len(des) < 2:
        return None, None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptors, des, k=2)
    good = [
        pair[0]
        for pair in pairs
        if len(pair) == 2 and pair[0].distance < SIFT_RATIO_TEST * pair[1].distance
    ]
    src = np.float32([keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    return adaptive_affine.candidates(src, dst)


def _received_coefficients(image, matrix, regions, num_blocks, carriers):
    if matrix is not None:
        h, w = image.shape[:2]
        image = cv2.warpAffine(
            image,
            cv2.invertAffineTransform(matrix),
            (w, h),
            flags=cv2.INTER_LANCZOS4,
            borderValue=(255, 255, 255),
        )
    y = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    values = []
    for region in regions:
        _, (lh, hl, _) = pywt.swt2(y[region].astype(float), "haar", level=1)[0]
        values.append(_block_dct(hl, lh, num_blocks)[carriers])
    return np.stack(values)


def _qim_confidence(values, alpha):
    scaled = values / alpha
    return float(2 * np.mean(np.abs(scaled - np.rint(scaled))))


def extract_watermark(
    wat_bgr,
    safe_des_orig,
    safe_kp_orig,
    alpha,
    list_pos,
    wm_shape,
    seed,
    use_affine_correction=True,
    inner_ratio=0,
    *,
    shared_permutation=False,
):
    """Decode configuration D using ordered ROI positions and the reference SIFT data.

    Set shared_permutation for payloads embedded with one order across all ROIs.
    Disabling affine correction keeps the payload order and skips registration.
    """
    length = int(np.prod(wm_shape))
    num_blocks, side = _roi_layout(length)
    h, w = wat_bgr.shape[:2]
    regions, ranks = [], []
    for rank, point in enumerate(list_pos):
        x, y = map(int, point.pt)
        aligned = align_roi_center_to_jpeg_grid(x, y, side // 2, w, h)
        if aligned is not None:
            _, _, left, top, right, bottom = aligned
            regions.append(np.s_[top:bottom, left:right])
            ranks.append(rank)
    if not regions:
        return np.zeros(wm_shape, dtype=np.uint8)

    primary = alternative = None
    if use_affine_correction:
        primary, alternative = _registration_candidates(
            wat_bgr, safe_des_orig, safe_kp_orig, side // 2, inner_ratio
        )
    indices = _carrier_indices(length)
    values = _received_coefficients(wat_bgr, primary, regions, num_blocks, indices)
    # The watermark bits are unknown here. Compare distances to QIM boundaries instead.
    if alternative is not None:
        other = _received_coefficients(wat_bgr, alternative, regions, num_blocks, indices)
        if _qim_confidence(other, alpha) > _qim_confidence(values, alpha):
            values = other

    # Restore watermark coordinates separately before pooling each ROI's evidence.
    votes = _soft_votes(values, alpha)
    restored = np.empty_like(votes)
    for i, rank in enumerate(ranks):
        order = _roi_order(length, seed, 0 if shared_permutation else rank)
        restored[i, order] = votes[i]
    return (restored.sum(axis=0) >= 0).astype(np.uint8).reshape(wm_shape)


# Image transformations for the demonstration benchmark


def attack_salt_pepper(img, amount=0.01):
    # Table S7 uses ceil(amount * H * W * 3 / 2) draws per polarity, with replacement.
    # randint excludes its upper bound. In BGR images this samples B and G only
    # and skips the last row and column. Pepper overwrites salt on a repeated index.
    out = img.copy()
    num_salt = np.ceil(amount * img.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in img.shape]
    out[tuple(coords)] = 255
    num_pepper = np.ceil(amount * img.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in img.shape]
    out[tuple(coords)] = 0
    return out


def attack_jpeg(img, quality=50):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encimg = cv2.imencode(".jpg", img, encode_param)
    return cv2.imdecode(encimg, 1)


def attack_gaussian_filter(img, size=3, sigma=0.1):
    return cv2.GaussianBlur(img, (size, size), sigma)


def attack_median_filter(img, size=3):
    return cv2.medianBlur(img, size)


def attack_average_filter(img, size=3):
    return cv2.blur(img, (size, size))


def attack_sharpening(img, amount=0.01):
    """Unsharp masking with a small gain to emulate mild sharpening."""
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0)
    gain = float(max(amount, 0.0) * 10.0)
    sharpened = cv2.addWeighted(img, 1.0 + gain, blurred, -gain, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def attack_rotation(img, angle=5):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))


def attack_cropping_corner(img, percent=25):
    out = img.copy()
    h, _ = img.shape[:2]
    side = int(np.sqrt(percent / 100) * h)
    out[0:side, 0:side] = 255
    return out


def attack_center_cropping(img, percent=50):
    """Mask a central square in white while retaining the original canvas size."""
    out = img.copy()
    h, w = img.shape[:2]
    side = int(np.sqrt(percent / 100) * h)
    start_h, start_w = (h - side) // 2, (w - side) // 2
    out[start_h : start_h + side, start_w : start_w + side] = 255
    return out


def attack_scaling(img, factor=0.9):
    h, w = img.shape[:2]
    res = cv2.resize(img, (int(w * factor), int(h * factor)))
    return cv2.resize(res, (w, h))


def attack_brightness(img, value=50):
    return cv2.convertScaleAbs(img, alpha=1, beta=value)


def attack_contrast(img, factor=1.2):
    return cv2.convertScaleAbs(img, alpha=factor, beta=0)


def attack_brightness_adjustment(img, factor=1.5):
    """Brightness scaling in HSV value channel."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float64)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def attack_speckle_noise(img, sigma=0.01):
    """Speckle (multiplicative) noise, common in radar/medical imaging."""
    noise = np.random.normal(0, sigma, img.shape)
    out = img.astype(np.float64) + img.astype(np.float64) * noise
    return np.clip(out, 0, 255).astype(np.uint8)


def attack_gamma_correction(img, gamma=1.2):
    """Gamma correction for nonlinear brightness transformation."""
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype(
        "uint8"
    )
    return cv2.LUT(img, table)


def attack_jpeg2000(img):
    """Round-trip the image through the default OpenCV JPEG 2000 codec."""
    _, encimg = cv2.imencode(".jp2", img)
    return cv2.imdecode(encimg, 1)


def attack_histogram_equalization(img):
    """Equalize the luminance histogram while preserving the chroma channels."""
    img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    return cv2.cvtColor(img_yuv, cv2.COLOR_YCrCb2BGR)


def attack_histogram_equalization_blend(img, blend=0.5):
    """Blend original luminance with equalized luminance."""
    blend = float(np.clip(blend, 0.0, 1.0))
    eq = attack_histogram_equalization(img)
    return cv2.addWeighted(eq, blend, img, 1.0 - blend, 0)


def get_attack_scenarios():
    """Return the demo cases in workbook order, including six legacy aliases."""
    return [
        ("Original_No_Attack", lambda x: x),
        ("No Attack", lambda x: x),
        ("JPEG_Q90", lambda x: attack_jpeg(x, 90)),
        ("JPEG_QF90", lambda x: attack_jpeg(x, 90)),
        ("JPEG_Q80", lambda x: attack_jpeg(x, 80)),
        ("JPEG_Q70", lambda x: attack_jpeg(x, 70)),
        ("SaltPepper_0.01", lambda x: attack_salt_pepper(x, 0.01)),
        ("SaltPepperNoise_0.01", lambda x: attack_salt_pepper(x, 0.01)),
        ("SaltPepper_0.05", lambda x: attack_salt_pepper(x, 0.05)),
        ("SaltPepper_0.1", lambda x: attack_salt_pepper(x, 0.1)),
        ("Sharpening_0.01", lambda x: attack_sharpening(x, 0.01)),
        ("Average_3x3", lambda x: attack_average_filter(x, 3)),
        ("AverageFiltering_3x3", lambda x: attack_average_filter(x, 3)),
        ("Median_3x3", lambda x: attack_median_filter(x, 3)),
        ("MedianFiltering_3x3", lambda x: attack_median_filter(x, 3)),
        ("Gaussian_3x3_s0.1", lambda x: attack_gaussian_filter(x, 3, 0.1)),
        ("GaussianBlur", lambda x: attack_gaussian_filter(x, 3, 0.8)),
        ("Gaussian_3x3_s0.2", lambda x: attack_gaussian_filter(x, 3, 0.2)),
        ("Gaussian_3x3_s0.5", lambda x: attack_gaussian_filter(x, 3, 0.5)),
        ("Gaussian_3x3_s0.7", lambda x: attack_gaussian_filter(x, 3, 0.7)),
        ("Gaussian_3x3_s0.9", lambda x: attack_gaussian_filter(x, 3, 0.9)),
        ("Gaussian_5x5_s0.1", lambda x: attack_gaussian_filter(x, 5, 0.1)),
        ("Gaussian_5x5_s0.2", lambda x: attack_gaussian_filter(x, 5, 0.2)),
        ("Gaussian_5x5_s0.5", lambda x: attack_gaussian_filter(x, 5, 0.5)),
        ("Gaussian_5x5_s0.7", lambda x: attack_gaussian_filter(x, 5, 0.7)),
        ("Gaussian_5x5_s0.9", lambda x: attack_gaussian_filter(x, 5, 0.9)),
        ("Gaussian_7x7_s0.1", lambda x: attack_gaussian_filter(x, 7, 0.1)),
        ("Gaussian_7x7_s0.2", lambda x: attack_gaussian_filter(x, 7, 0.2)),
        ("Gaussian_7x7_s0.5", lambda x: attack_gaussian_filter(x, 7, 0.5)),
        ("Gaussian_7x7_s0.7", lambda x: attack_gaussian_filter(x, 7, 0.7)),
        ("Gaussian_7x7_s0.9", lambda x: attack_gaussian_filter(x, 7, 0.9)),
        ("Rotate_1deg", lambda x: attack_rotation(x, 1)),
        ("Rotate_1.5deg", lambda x: attack_rotation(x, 1.5)),
        ("Rotate_2deg", lambda x: attack_rotation(x, 2)),
        ("Rotate_5deg", lambda x: attack_rotation(x, 5)),
        ("Rotate_10deg", lambda x: attack_rotation(x, 10)),
        ("Rotation_10", lambda x: attack_rotation(x, 10)),
        ("Rotate_20deg", lambda x: attack_rotation(x, 20)),
        ("Rotate_30deg", lambda x: attack_rotation(x, 30)),
        ("Rotate_45deg", lambda x: attack_rotation(x, 45)),
        ("Rotate_90deg", lambda x: attack_rotation(x, 90)),
        ("Cropping_10%", lambda x: attack_center_cropping(x, 10)),
        ("CornerCrop_25%", lambda x: attack_cropping_corner(x, 25)),
        ("CornerCrop_30%", lambda x: attack_cropping_corner(x, 30)),
        ("CornerCrop_35%", lambda x: attack_cropping_corner(x, 35)),
        ("CenterCrop_20%", lambda x: attack_center_cropping(x, 20)),
        ("CenterCrop_25%", lambda x: attack_center_cropping(x, 25)),
        ("CenterCrop_30%", lambda x: attack_center_cropping(x, 30)),
        ("Scale_0.9", lambda x: attack_scaling(x, 0.9)),
        ("Scale_0.7", lambda x: attack_scaling(x, 0.7)),
        ("Brightness_+50", lambda x: attack_brightness(x, 50)),
        ("Brightness_+60", lambda x: attack_brightness(x, 60)),
        ("Contrast_1.2", lambda x: attack_contrast(x, 1.2)),
        ("Contrast_1.4", lambda x: attack_contrast(x, 1.4)),
        ("BrightnessAdjustment_1.5", lambda x: attack_brightness_adjustment(x, 1.5)),
        ("Speckle_0.01", lambda x: attack_speckle_noise(x, 0.01)),
        ("Speckle_0.02", lambda x: attack_speckle_noise(x, 0.02)),
        ("Gamma_0.5", lambda x: attack_gamma_correction(x, 0.5)),
        ("Gamma_0.8", lambda x: attack_gamma_correction(x, 0.8)),
        ("JPEG2000", lambda x: attack_jpeg2000(x)),
        ("HistogramEqualization_0.5", lambda x: attack_histogram_equalization_blend(x, 0.5)),
        ("HistogramEqualization", lambda x: attack_histogram_equalization(x)),
    ]


def optimize_alpha_bayesian(
    host_paths,
    wm_raw_path,
    MODE,
    text_input,
    N,
    seed,
    use_affine_correction=False,
    alpha_min=40.0,
    alpha_max=180.0,
    n_trials=30,
    psnr_min=30.0,
    ssim_min=None,
    nc_min=0.85,
    weight_psnr=0.45,
    weight_nc=0.55,
    weight_ber=0.20,
    psnr_ref=50.0,
    psnr_penalty=0.05,
    nc_penalty=3.0,
    ssim_penalty=8.0,
    attack_names=None,
    random_seed=42,
):
    """Run the optional Optuna baseline. The default image workflow uses CTF-5."""
    try:
        optuna = importlib.import_module("optuna")
    except ImportError:
        raise ImportError("Missing optuna package. Install it with: pip install optuna")

    if isinstance(host_paths, str):
        host_paths = [host_paths]
    host_paths = list(host_paths)
    if len(host_paths) == 0:
        raise ValueError("host_paths is empty.")

    if MODE == "text":
        wm_bin_raw = text_to_bin_image(text_input)
        wm_raw = wm_bin_raw * 255
    else:
        wm_raw = cv2.imread(wm_raw_path, cv2.IMREAD_GRAYSCALE)

    if wm_raw is None:
        raise ValueError("Unable to read input watermark.")

    orig_h, orig_w = wm_raw.shape
    wm_padded, _ = pad_watermark(wm_raw, color=255)
    wm_orig_bin = (wm_raw > 127).astype(np.uint8)
    wm = (wm_padded > 127).astype(np.uint8)

    all_attacks = get_attack_scenarios()
    if attack_names:
        selected_attacks = [(name, fn) for name, fn in all_attacks if name in set(attack_names)]
        if len(selected_attacks) == 0:
            raise ValueError("No valid attack found in attack_names.")
    else:
        selected_attacks = [
            ("Original_No_Attack", lambda x: x),
            ("JPEG_Q70", lambda x: attack_jpeg(x, 70)),
            ("JPEG_Q50", lambda x: attack_jpeg(x, 50)),
            ("SaltPepper_0.05", lambda x: attack_salt_pepper(x, 0.05)),
            ("Rotate_5deg", lambda x: attack_rotation(x, 5)),
            ("CenterCrop_25%", lambda x: attack_center_cropping(x, 25)),
        ]

    weight_sum = max(weight_psnr + weight_nc, 1e-12)
    weight_psnr_norm = weight_psnr / weight_sum
    weight_nc_norm = weight_nc / weight_sum

    def objective(trial):
        alpha_val = trial.suggest_float("alpha", alpha_min, alpha_max)

        # Fix per-trial randomness so BO compares alpha values fairly.
        trial_seed = int(random_seed + trial.number * 1009)
        np.random.seed(trial_seed)

        psnr_vals, ssim_vals, nc_vals, ber_vals = [], [], [], []
        valid_runs = 0

        for host_path in host_paths:
            host = cv2.imread(host_path)
            if host is None:
                continue

            wat, _, pos, safe_des_orig, safe_kp_orig = embed_watermark(
                host, wm, alpha_val, N, seed
            )
            if len(pos) == 0:
                continue

            for attack_idx, (_, attack_fn) in enumerate(selected_attacks):
                np.random.seed(trial_seed + attack_idx)
                att_img = attack_fn(wat)
                ext_padded = extract_watermark(
                    att_img,
                    safe_des_orig,
                    safe_kp_orig,
                    alpha_val,
                    pos,
                    wm.shape,
                    seed=seed,
                    use_affine_correction=use_affine_correction,
                )
                ext = ext_padded[:orig_h, :orig_w]
                psnr, ssim, nc, ber = evaluate(host, att_img, wm_orig_bin, ext)
                psnr_vals.append(psnr)
                ssim_vals.append(ssim)
                nc_vals.append(nc)
                ber_vals.append(ber)
                valid_runs += 1

        if valid_runs == 0:
            return -1e6

        avg_psnr = float(np.mean(psnr_vals))
        avg_ssim = float(np.mean(ssim_vals))
        avg_nc = float(np.mean(nc_vals))
        avg_ber = float(np.mean(ber_vals))

        norm_psnr = float(np.clip(avg_psnr / max(psnr_ref, 1e-12), 0.0, 1.0))
        norm_nc = float(np.clip(avg_nc, 0.0, 1.0))

        penalty = (
            max(0.0, psnr_min - avg_psnr) * psnr_penalty
            + max(0.0, nc_min - avg_nc) * nc_penalty
        )
        if ssim_min is not None:
            penalty += max(0.0, ssim_min - avg_ssim) * ssim_penalty

        score = (
            weight_psnr_norm * norm_psnr
            + weight_nc_norm * norm_nc
            - weight_ber * avg_ber
            - penalty
        )

        trial.set_user_attr("avg_psnr", avg_psnr)
        trial.set_user_attr("avg_ssim", avg_ssim)
        trial.set_user_attr("avg_nc", avg_nc)
        trial.set_user_attr("avg_ber", avg_ber)
        trial.set_user_attr("norm_psnr", norm_psnr)
        trial.set_user_attr("norm_nc", norm_nc)
        trial.set_user_attr("penalty", penalty)

        return score

    sampler = optuna.samplers.TPESampler(seed=random_seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_alpha = float(study.best_params["alpha"])
    best_score = float(study.best_value)
    best_trial = study.best_trial
    print(
        f"[*] BO done | best_alpha={best_alpha:.3f} | score={best_score:.4f} | "
        f"PSNR={best_trial.user_attrs.get('avg_psnr', 0.0):.3f} | "
        f"SSIM={best_trial.user_attrs.get('avg_ssim', 0.0):.4f} | "
        f"NC={best_trial.user_attrs.get('avg_nc', 0.0):.4f} | "
        f"BER={best_trial.user_attrs.get('avg_ber', 1.0):.4f} | "
        f"penalty={best_trial.user_attrs.get('penalty', 0.0):.4f}"
    )

    return best_alpha, best_score, study


# Text framing and evaluation


def text_to_bin_image(text):
    """Convert text to bits and repeat each bit 3x for robustness."""
    bits = "".join(format(ord(c), "08b") for c in text)

    # Adjacent triplets are decoded by majority vote.
    robust_bits = "".join(b * 3 for b in bits)
    bit_array = np.array([int(b) for b in robust_bits], dtype=np.uint8)

    num_bits = len(bit_array)
    side = int(np.ceil(np.sqrt(num_bits)))
    if side % 4 != 0:
        side = ((side // 4) + 1) * 4
    side = max(side, 32)  # Minimum size is 32x32

    total_pixels = side * side
    bit_array = np.pad(bit_array, (0, total_pixels - len(bit_array)), "constant")

    print(
        f"[*] Text '{text[:10]}...' -> embed {len(bits)} raw bits (total protected bits: {num_bits}) -> matrix {side}x{side}"
    )
    return bit_array.reshape((side, side))


def bin_image_to_text(bin_img):
    """Decode bits using majority voting over triplets."""
    bits = bin_img.flatten()
    decoded_bits = []

    for i in range(0, len(bits), 3):
        triplet = bits[i : i + 3]
        if len(triplet) < 3:
            break
        decoded_bits.append(1 if np.sum(triplet) >= 2 else 0)

    chars = []
    for i in range(0, len(decoded_bits), 8):
        byte = decoded_bits[i : i + 8]
        if len(byte) < 8:
            break
        char_code = int("".join(map(str, byte)), 2)
        if char_code == 0:
            break  # Stop at padding
        chars.append(chr(char_code))
    return "".join(chars)


def evaluate(orig, wat, wm, ext_wm):
    psnr = cv2.PSNR(orig, wat)
    ssim_val = ssim_func(orig, wat, channel_axis=2)

    wm_bin = (wm > 0).astype(np.float64)
    ext_bin = (ext_wm > 0).astype(np.float64)

    numerator = np.sum(wm_bin * ext_bin)
    denominator = np.sqrt(np.sum(wm_bin**2) * np.sum(ext_bin**2))
    nc = numerator / (denominator + 1e-12)

    ber = np.sum(wm_bin != ext_bin) / wm_bin.size

    return psnr, ssim_val, nc, ber


def pad_watermark(wm, color=255):
    h, w = wm.shape[:2]
    side = max(h, w)
    if side % 4 != 0:
        side = ((side // 4) + 1) * 4
    pad_h = side - h
    pad_w = side - w
    padded_wm = cv2.copyMakeBorder(wm, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=color)
    return padded_wm, (h, w)


# Single-host benchmark and file export


def main(
    host_path, wm_raw_path, MODE, text_input, alpha_val, N, seed, use_affine_correction=True
):
    """Write the image pairs and a workbook sheet for one host at a fixed strength."""
    host = cv2.imread(host_path)

    host_name = os.path.splitext(os.path.basename(host_path))[0]

    result_base = os.path.join("results", host_name)
    attack_dir = os.path.join(result_base, "attack")
    recover_dir = os.path.join(result_base, "recover")

    os.makedirs(attack_dir, exist_ok=True)
    os.makedirs(recover_dir, exist_ok=True)
    print(f"[+] Created directory: {attack_dir}")
    print(f"[+] Created directory: {recover_dir}")
    print(f"[*] Affine correction mode: {'ON' if use_affine_correction else 'OFF'}")

    if MODE == "text":
        wm_bin_raw = text_to_bin_image(text_input)
        wm_raw = wm_bin_raw * 255
    else:
        wm_raw = cv2.imread(wm_raw_path, cv2.IMREAD_GRAYSCALE)

    if host is None or wm_raw is None:
        print("Error: input file not found.")
    else:
        # Remove any padding before scoring the recovered payload.

        orig_h, orig_w = wm_raw.shape
        wm_padded, _ = pad_watermark(wm_raw, color=255)

        wm_orig_bin = (wm_raw > 127).astype(np.uint8)
        wm = (wm_padded > 127).astype(np.uint8)
        cv2.imwrite("results/watermark_binary.jpg", (wm * 255).astype(np.uint8))
        if wm_padded.shape != wm_raw.shape:
            print(f"[*] Watermark padded: {wm_raw.shape} -> {wm_padded.shape}")

        print(f"Embedded watermark size: {wm.shape}")

        print("--- Running watermark embedding ---")
        wat, _, pos, safe_des_orig, safe_kp_orig = embed_watermark(host, wm, alpha_val, N, seed)
        attacks = get_attack_scenarios()

        print(f"\n{'Attack':<25} | {'PSNR':<8.2} | {'SSIM':<8.4} | {'NC':<8.4} | {'BER':<8.4}")
        print("-" * 55)

        results_list = []
        excel_final_path = "results/watermark_evaluation_summary.xlsx"
        for name, func in attacks:
            # Use the first matched evaluation seed independently of the payload key.
            state = np.random.get_state()
            try:
                np.random.seed(BENCHMARK_NOISE_SEED)
                att_img = func(wat)
            finally:
                np.random.set_state(state)
            cv2.imwrite(os.path.join(attack_dir, f"attack_{name}.png"), att_img)
            ext_padded = extract_watermark(
                att_img,
                safe_des_orig,
                safe_kp_orig,
                alpha_val,
                pos,
                wm.shape,
                seed=seed,
                use_affine_correction=use_affine_correction,
            )
            ext = ext_padded[:orig_h, :orig_w]
            psnr, ssim, nc, ber = evaluate(host, att_img, wm_orig_bin, ext)

            row = {
                "Attack": name,
                "Alpha": round(float(alpha_val), 4),
                "PSNR": round(psnr, 4),
                "SSIM": round(ssim, 4),
                "NC": round(nc, 4),
                "BER": round(ber, 4),
            }

            if MODE == "text":
                extracted_text = bin_image_to_text(ext)
                print(
                    f"{name:<25} | {psnr:<8.2f} | {ssim:<8.4f} | {nc:<8.4f} | {ber:<8.4f} | Extracted text: {extracted_text}"
                )
            else:
                print(f"{name:<25} | {psnr:<8.2f} | {ssim:<8.4f} | {nc:<8.4f} | {ber:<8.4f}")

            results_list.append(row)

            cv2.imwrite(os.path.join(recover_dir, f"recovered_{name}.png"), ext * 255)

        df = pd.DataFrame(results_list)

        if not os.path.exists(excel_final_path):
            with pd.ExcelWriter(excel_final_path, engine="openpyxl") as writer:
                df.to_excel(writer, sheet_name=host_name, index=False)
        else:
            with pd.ExcelWriter(
                excel_final_path, engine="openpyxl", mode="a", if_sheet_exists="replace"
            ) as writer:
                # Repeating a host replaces its sheet in this working directory.
                df.to_excel(writer, sheet_name=host_name, index=False)

        print("-" * 55)
        print(f"Results were saved to '{result_base}/'.")
        print(f"  - Attacked images: {attack_dir}")
        print(f"  - Recovered images: {recover_dir}")
        print(f"[*] Updated results for host image '{host_name}' in file: {excel_final_path}")
