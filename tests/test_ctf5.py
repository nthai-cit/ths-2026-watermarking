"""Check the search order, tie handling, noise state and command defaults."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from models import ctf5
from scripts.main import build_parser


class CTF5Tests(unittest.TestCase):
    def test_order_and_ties(self):
        for scores, pair, winner in [
            ({85: 1, 89: 2}, [94, 89], 89),
            ({120: 1, 111: 2}, [111, 116], 111),
            ({102: 2, 85: 1}, [94, 111], 102),
            ({102: 2, 120: 1, 111: 3, 94: 3}, [111, 94], 111),
            ({}, [94, 89], 85),
        ]:
            best, history = ctf5.search(lambda a: {"J": scores.get(a, 0)})
            self.assertEqual([t["alpha"] for t in history], [85, 102, 120] + pair)
            self.assertEqual(best["alpha"], winner)

    def test_objective(self):
        self.assertAlmostEqual(ctf5.objective(60, 1, 0), 1)
        self.assertAlmostEqual(ctf5.objective(37, 0.8, 0.2), 0.37 + 0.4 - 0.04 - 0.05 - 0.3)
        with self.assertRaises(ValueError):
            ctf5.search(lambda a: {"J": float("nan")})

    def test_no_roi(self):
        with self.assertRaises(ctf5.NoValidROI), contextlib.redirect_stdout(io.StringIO()):
            ctf5.optimize_alpha_ctf5(
                np.zeros((256, 256, 3), np.uint8), np.zeros((64, 64), np.uint8)
            )

    def test_padded_input_noise_and_rng(self):
        host = np.full((64, 64, 3), 127, np.uint8)
        payload = np.full((7, 11), 255, np.uint8)
        recovered = np.zeros((12, 12), np.uint8)
        recovered[:7, :11] = 1
        np.random.seed(197)
        expected = np.random.RandomState(197).rand()
        with (
            patch.object(ctf5.pipe, "prepare_embedding") as prepare,
            patch.object(ctf5.pipe, "extract_watermark", return_value=recovered) as extract,
        ):
            prepare.return_value.positions = [1]
            prepare.return_value.render.return_value = host
            _, _, trials = ctf5.optimize_alpha_ctf5(host, payload, 3, 19, False)
        self.assertEqual(np.random.rand(), expected)
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(prepare.return_value.render.call_count, 5)
        self.assertEqual(extract.call_count, 30)
        self.assertEqual(prepare.call_args.args[2:], (3, 19))
        self.assertEqual(extract.call_args.args[6], 19)
        self.assertFalse(extract.call_args.kwargs["use_affine_correction"])
        for trial in trials:
            self.assertEqual(trial["means"]["ber"], 0)
        for args in extract.call_args_list[3::6]:
            np.testing.assert_array_equal(args.args[0], extract.call_args_list[3].args[0])

    def test_cli_defaults_and_baselines(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args([]).alpha_method, "ctf5")
        self.assertTrue(parser.parse_args([]).auto_optimize_alpha_per_image)
        self.assertEqual(parser.parse_args(["--alpha-method", "bo"]).alpha_method, "bo")
        args = parser.parse_args(["--no-auto-optimize-alpha-per-image", "--alpha", "95"])
        self.assertFalse(args.auto_optimize_alpha_per_image)
        self.assertEqual(args.alpha, 95)
