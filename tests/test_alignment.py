"""Check the geometric validity tests applied to candidate transforms."""

import unittest

import numpy as np

from models.watermark_pipeline import AFFINE_SCALE_EPS, valid_affine_alignment


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.xy = np.array(
            [[0, 0], [5, 0], [0, 5], [5, 5], [9, 1], [9, 3], [9, 4], [9, 5]], np.float32
        ).reshape(-1, 1, 2)
        self.mask = np.array([1, 1, 1, 1, 1, 1, 0, 0], np.uint8).reshape(-1, 1)
        self.matrix = np.eye(2, 3)

    def test_consensus_threshold(self):
        self.assertTrue(valid_affine_alignment(self.matrix, self.mask, self.xy, self.xy))
        self.mask[5] = 0
        self.assertFalse(valid_affine_alignment(self.matrix, self.mask, self.xy, self.xy))
        self.assertFalse(
            valid_affine_alignment(self.matrix, self.mask[:3], self.xy[:3], self.xy[:3])
        )

    def test_ninety_degree_rotation(self):
        matrix = np.array([[0.0, -1.0, 10.0], [1.0, 0.0, 5.0]])
        dst = self.xy @ matrix[:, :2].T + matrix[:, 2]
        self.assertTrue(valid_affine_alignment(matrix, self.mask, self.xy, dst))

    def test_singular_and_nonfinite(self):
        for scale in (0.0, AFFINE_SCALE_EPS, np.nan, np.inf):
            with self.subTest(scale=scale):
                matrix = np.array([[scale, 0.0, 100.0], [0.0, scale, 50.0]])
                self.assertFalse(valid_affine_alignment(matrix, self.mask, self.xy, self.xy))
        self.assertFalse(valid_affine_alignment(None, None, self.xy, self.xy))

    def test_count_locations_only_among_inliers(self):
        # Outliers add new coordinates but must not rescue a collapsed consensus.
        for n in (1, 3, 4):
            repeated = self.xy.copy()
            repeated[n:6] = repeated[0]
            for src, dst in ((self.xy, repeated), (repeated, self.xy)):
                self.assertEqual(
                    valid_affine_alignment(self.matrix, self.mask, src, dst), n >= 4
                )
