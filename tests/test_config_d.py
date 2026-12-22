"""Regression checks for the production configuration D, without archived images."""

import contextlib
import io
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from models import adaptive_affine as affine
from models import watermark_pipeline as pipe


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        points = [(x, y) for x in (0, 60, 120) for y in (0, 60, 120)]
        self.points = np.float32(points).reshape(-1, 1, 2)

    def test_known_shear(self):
        matrix = np.array([[1.0, 0.10, -6.0], [0.0, 1.0, 4.0]])
        target = cv2.transform(self.points, matrix)
        first, second = affine.candidates(self.points, target)
        np.testing.assert_allclose(first, matrix, atol=1e-5)
        self.assertIsNone(second)

    def test_small_consensus_requires_qim(self):
        matrix = np.array([[1.0, 0.10, -6.0], [0.0, 1.0, 4.0]])
        pts = self.points[:7]
        target = cv2.transform(pts, matrix)
        _, second = affine.candidates(pts, target)
        np.testing.assert_allclose(second, matrix, atol=1e-5)

    def test_similarity_stays_partial(self):
        matrix = cv2.getRotationMatrix2D((60, 60), 22, 0.85)
        first, second = affine.candidates(self.points, cv2.transform(self.points, matrix))
        np.testing.assert_allclose(first, matrix, atol=1e-5)
        self.assertIsNone(second)

    def test_bad_full_geometry(self):
        pts = self.points
        for lin in (np.diag([1.0, 0.0]), np.diag([-1.0, 1.0])):
            full = np.column_stack((lin, np.zeros(2)))
            with patch.object(
                cv2, "estimateAffine2D", return_value=(full, np.ones((9, 1), np.uint8))
            ):
                first, other = affine.candidates(pts, pts)
                np.testing.assert_allclose(first, np.eye(2, 3), atol=1e-6)
                self.assertIsNone(other)
        self.assertEqual(affine.candidates(pts[:3], pts[:3]), (None, None))

    def test_refinement_preserves_similarity_and_handles_rank_loss(self):
        pts = self.points
        target = pts.copy()
        target[-1, 0, 1] += 2.0
        fit = affine.Fit(np.eye(2, 3), np.ones((len(pts), 1), np.uint8))
        refined = affine.refine(pts, target, fit, False)
        self.assertEqual(refined[0, 0], refined[1, 1])
        self.assertEqual(refined[0, 1], -refined[1, 0])
        collapsed = np.zeros_like(pts)
        np.testing.assert_array_equal(affine.refine(collapsed, pts, fit, True), fit.matrix)


class PayloadTests(unittest.TestCase):
    def test_per_roi_payload_and_repeatability(self):
        rng = np.random.default_rng(42)
        host = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        wm = rng.integers(0, 2, (32, 32), dtype=np.uint8)
        with contextlib.redirect_stdout(io.StringIO()):
            plan = pipe.prepare_embedding(host, wm, 3, 19)
        self.assertGreaterEqual(len(plan.positions), 2)
        for rank, bits in enumerate(plan.roi_bits):
            expected = np.random.RandomState(19 + rank).permutation(wm.size)
            np.testing.assert_array_equal(bits, wm.ravel()[expected])
        np.testing.assert_array_equal(plan.render(93), plan.render(93))

    def test_inverse_permutation_before_vote_and_legacy_order(self):
        img = np.zeros((128, 128, 3), np.uint8)
        wm = np.random.default_rng(98).integers(0, 2, (8, 8), dtype=np.uint8)
        pos = [cv2.KeyPoint(24.0, 24.0, 1.0), cv2.KeyPoint(80.0, 80.0, 1.0)]
        for shared in (False, True):
            payloads = [
                wm.ravel()[np.random.RandomState(seed).permutation(wm.size)]
                for seed in [42, 42 if shared else 43]
            ]
            values = np.where(np.stack(payloads), 50.0, -50.0)
            with patch.object(pipe, "_received_coefficients", return_value=values):
                got = pipe.extract_watermark(
                    img,
                    None,
                    None,
                    100,
                    pos,
                    wm.shape,
                    42,
                    use_affine_correction=False,
                    shared_permutation=shared,
                )
            np.testing.assert_array_equal(got, wm)

    def test_qim_prefers_stronger_evidence_and_keeps_primary_on_tie(self):
        image = np.zeros((80, 80, 3), np.uint8)
        position = [cv2.KeyPoint(32.0, 32.0, 1.0)]
        for primary, expected in [(-10.0, 1), (-50.0, 0)]:
            with (
                patch.object(
                    pipe, "_registration_candidates", return_value=(None, np.eye(2, 3))
                ),
                patch.object(
                    pipe,
                    "_received_coefficients",
                    side_effect=[np.full((1, 64), primary), np.full((1, 64), 50.0)],
                ),
            ):
                bits = pipe.extract_watermark(image, None, None, 100, position, (8, 8), 42)
            np.testing.assert_array_equal(bits, np.full((8, 8), expected))

    def test_no_features_uses_unwarped_image(self):
        img = np.zeros((128, 128, 3), np.uint8)
        pos = [cv2.KeyPoint(32.0, 32.0, 1.0)]
        with patch.object(cv2, "warpAffine", side_effect=AssertionError):
            a = pipe.extract_watermark(img, None, None, 100, pos, (8, 8), 42)
            b = pipe.extract_watermark(img, None, None, 100, pos, (8, 8), 42, False)
        np.testing.assert_array_equal(a, b)
