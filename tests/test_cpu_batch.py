"""Numerical and ordering invariants for the batched CPU codec."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from models import watermark_pipeline as pipe


class BatchTests(unittest.TestCase):
    def test_dct_and_inverse_match_scalar_order(self):
        rng = np.random.default_rng(9)
        bands = [rng.normal(size=(32, 32)) for _ in range(2)]
        count = 37  # Stop halfway through the last row of occupied blocks.
        dct = pipe._block_dct(*bands, count)
        out = pipe._put_blocks(*bands, dct)
        expected = [b.copy() for b in bands]
        for i in range(count):
            y, x = divmod(i, 8)
            r = np.s_[4 * y : 4 * y + 4, 4 * x : 4 * x + 4]
            for b in range(2):
                ref = pipe.apply_dct2(pipe.redistribute_block(bands[b][r]))
                np.testing.assert_array_equal(dct[2 * i + b], ref)
                expected[b][r] = pipe.redistribute_block(pipe.apply_idct2(ref), undo=True)
        np.testing.assert_array_equal(out, expected)

    def test_boundary_decisions(self):
        for alpha in (85, 102, 111.25):
            vals = np.arange(-5, 5.5, 0.5) * alpha
            vals = np.concatenate(
                [vals, np.nextafter(vals, -np.inf), np.nextafter(vals, np.inf)]
            )
            for bit in (0, 1):
                expected = []
                votes = []
                for val in vals:
                    k = np.floor(np.ceil(val / alpha) / 2)
                    q1 = 2 * k * alpha + (0.5 if bit else -0.5) * alpha
                    q2 = 2 * k * alpha + (-1.5 if bit else 1.5) * alpha
                    expected.append(q2 if abs(val - q2) < abs(val - q1) else q1)
                    hard = int(np.ceil(val / alpha)) % 2
                    r = np.abs(val - np.round(val / alpha) * alpha) / alpha
                    p = np.clip(0.5 + r, 0.5 + 1e-6, 1.0 - 1e-6)
                    llr = np.log(p / (1.0 - p))
                    votes.append(llr if hard else -llr)
                np.testing.assert_array_equal(
                    pipe._quantize(vals, np.full(len(vals), bit), alpha), expected
                )
                np.testing.assert_allclose(
                    pipe._soft_votes(vals, alpha), votes, rtol=1e-14, atol=1e-15
                )

    def test_partial_last_block(self):
        with patch.object(pipe, "COEFF_POS", [(1, 1), (0, 2), (3, 0)]):
            selectors = pipe._carrier_indices(7)
            self.assertEqual(
                list(zip(*selectors)),
                [(0, 1, 1), (0, 0, 2), (0, 3, 0), (1, 1, 1), (1, 0, 2), (1, 3, 0), (2, 1, 1)],
            )
            self.assertEqual(pipe._roi_layout(7), (2, 32))

    def test_preparation_is_reusable(self):
        rng = np.random.default_rng(98)
        host = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        wm = rng.integers(0, 2, size=(32, 32), dtype=np.uint8)
        original = host.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            prepared = pipe.prepare_embedding(host, wm, 2, 19)
            self.assertTrue(prepared.positions)
            first = prepared.render(85)
            other = prepared.render(120)
            self.assertFalse(np.array_equal(first, other))
            np.testing.assert_array_equal(first, prepared.render(85))
            np.testing.assert_array_equal(host, original)
            np.testing.assert_array_equal(other, pipe.embed_watermark(host, wm, 120, 2, 19)[0])

    def test_entropy_matches_histogram(self):
        x = np.arange(256, dtype=np.uint8).reshape(16, 16)[:, 2:]
        self.assertEqual(pipe.calculate_entropy(x), pipe.calculate_entropy(x.astype(float)))
