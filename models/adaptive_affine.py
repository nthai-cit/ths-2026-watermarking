"""Registration for configuration D. Matrices map reference points to received points."""

from typing import NamedTuple

import cv2
import numpy as np


RANSAC_THRESHOLD = 3.0
MIN_FULL_INLIERS = 8
MIN_ANISOTROPY = 1.02
MAX_ERROR_RATIO = 0.5
IRLS_ITERATIONS = 5
MIN_AFFINE_MATCHES = 2
MIN_AFFINE_INLIERS = 4
MIN_AFFINE_INLIER_RATIO = 0.75
MIN_AFFINE_UNIQUE_POINTS = 4
AFFINE_SCALE_EPS = 1e-6


class Fit(NamedTuple):
    matrix: np.ndarray
    mask: np.ndarray


def valid_affine_alignment(matrix, inlier_mask, src_pts, dst_pts):
    """Reject singular fits and consensus supported by too few distinct locations."""
    if matrix is None or inlier_mask is None or not np.isfinite(matrix).all():
        return False
    if np.hypot(matrix[0, 0], matrix[1, 0]) <= AFFINE_SCALE_EPS:
        return False
    keep = inlier_mask.ravel().astype(bool)
    count = np.count_nonzero(keep)
    if count < MIN_AFFINE_INLIERS or count < MIN_AFFINE_INLIER_RATIO * len(src_pts):
        return False
    # Several SIFT descriptors can share the same pixel coordinates.
    return all(
        len(np.unique(points.reshape(-1, 2)[keep], axis=0)) >= MIN_AFFINE_UNIQUE_POINTS
        for points in (src_pts, dst_pts)
    )


def _errors(src, dst, matrix):
    predicted = src.reshape(-1, 2) @ matrix[:, :2].T + matrix[:, 2]
    return np.linalg.norm(predicted - dst.reshape(-1, 2), axis=1)


def refine(src, dst, fit, full):
    """Huber IRLS on the RANSAC consensus. Keep the original fit on numerical failure."""
    if fit is None:
        return None
    original, mask = fit
    keep = mask.ravel().astype(bool)
    x = src.reshape(-1, 2)[keep].astype(float)
    y = dst.reshape(-1, 2)[keep].astype(float)
    cx, cy = x.mean(0), y.mean(0)
    u, v = x - cx, y - cy
    if full:
        design = np.column_stack((u, np.ones(len(u))))
        target = v
    else:
        # Constrain the two rows to a common scale and rotation.
        design = np.empty((2 * len(u), 4))
        design[::2] = np.column_stack((u[:, 0], -u[:, 1], np.ones(len(u)), np.zeros(len(u))))
        design[1::2] = np.column_stack((u[:, 1], u[:, 0], np.zeros(len(u)), np.ones(len(u))))
        target = v.ravel()

    matrix = original
    for iteration in range(IRLS_ITERATIONS):
        errors = _errors(x, y, matrix)
        if iteration == 0:
            if errors.max() < 1e-7:
                return original
            cutoff = max(0.05, 1.345 * np.median(errors) / np.sqrt(2 * np.log(2)))
        weights = np.sqrt(np.minimum(1.0, cutoff / np.maximum(1e-12, errors)))
        if not full:
            weights = np.repeat(weights, 2)
        try:
            coef, _, rank, _ = np.linalg.lstsq(
                design * weights[:, None],
                target * (weights[:, None] if full else weights),
                rcond=None,
            )
        except np.linalg.LinAlgError:
            return original
        if rank < design.shape[1]:
            return original
        if full:
            linear, offset = coef[:2].T, coef[2]
        else:
            a, b = coef[:2]
            linear, offset = np.array([[a, -b], [b, a]]), coef[2:]
        updated = np.column_stack((linear, cy + offset - linear @ cx))
        if not np.isfinite(updated).all() or np.linalg.det(linear) <= 0:
            return original
        move = np.max(np.abs(updated - matrix))
        matrix = updated
        if move < 1e-6:
            break
    if np.linalg.svd(matrix[:, :2], compute_uv=False)[1] <= AFFINE_SCALE_EPS:
        return original
    return matrix


def candidates(src, dst):
    """Return a primary warp and, only for uncertain geometry, a Full alternative.

    None as the primary matrix means read the unwarped image. The eight-inlier
    gate controls automatic selection. The QIM path can inspect a smaller
    consensus only after the usual validity and anisotropy checks.
    """
    if len(src) < MIN_AFFINE_INLIERS:
        return None, None
    partial = Fit(
        *cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THRESHOLD
        )
    )
    full = Fit(
        *cv2.estimateAffine2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THRESHOLD
        )
    )
    primary = partial if valid_affine_alignment(*partial, src, dst) else None
    if valid_affine_alignment(*full, src, dst):
        linear = full.matrix[:, :2]
        major, minor = np.linalg.svd(linear, compute_uv=False)
        if (
            minor > AFFINE_SCALE_EPS
            and np.linalg.det(linear) > 0
            and major / minor > MIN_ANISOTROPY
        ):
            # Compare both raw fits on the same matches, including outliers.
            refined_full = refine(src, dst, full, True)
            if (
                full.mask.sum() >= MIN_FULL_INLIERS
                and partial.matrix is not None
                and np.isfinite(partial.matrix).all()
            ):
                ep = np.median(_errors(src, dst, partial.matrix))
                ef = np.median(_errors(src, dst, full.matrix))
                if ep > 0 and ef / ep < MAX_ERROR_RATIO:
                    return refined_full, None
            return refine(src, dst, primary, False), refined_full
    return refine(src, dst, primary, False), None
