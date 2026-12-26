"""Keep the compression treatment isolated from scoring and label information."""

from pathlib import Path
import tempfile
from unittest import TestCase

import numpy as np
from PIL import Image

from experiments.pi_registration.screw import local_distance, unit
from experiments.rq3.bank import Bank, allocate, foreground
from experiments.rq3.evaluate import paired_interval
from experiments.rq3.score import calibrate, load_profile


class TestSpatialAllocation(TestCase):
    def setUp(self):
        self.x = np.random.default_rng(2026).standard_normal((5, 256, 7)).astype(np.float32)

    def test_different_allocations_same_bytes(self):
        # The last 128 grid locations have four identical normal observations.
        fit = self.x[:4].copy()
        fit[:, 128:] = fit[0, 128:]
        for k in (2, 3):
            uniform = allocate(fit, "uniform", k)
            adaptive = allocate(fit, "adaptive", k)
            self.assertEqual(adaptive.nbytes, uniform.nbytes)
            self.assertEqual(len(adaptive.vectors), k * 256)
            self.assertTrue((uniform.counts == k).all())
            self.assertGreater(adaptive.counts[:128].mean(), adaptive.counts[128:].mean())
            self.assertTrue(np.all((adaptive.counts >= 1) & (adaptive.counts <= 4)))
            self.assertEqual(len(adaptive.positions), len(adaptive.vectors))
        ties = np.repeat(fit[:1], 4, axis=0)
        self.assertTrue((allocate(ties, "adaptive", 2).counts == 2).all())
        with self.assertRaises(ValueError):
            allocate(fit[:3], "uniform", 2)

    def test_exact_full_and_brute_force_sparse_search(self):
        for folded in (True, False):
            prior = local_distance(self.x[-1], unit(self.x[:4]), folded)
            np.testing.assert_array_equal(
                allocate(self.x[:4], "full", 4).distance(self.x[-1], folded), prior
            )
            bank = allocate(self.x[:4], "adaptive", 2)
            row, col = np.divmod(bank.positions, 16)
            expected = []
            for i, q in enumerate(unit(self.x[-1])):
                y, x = divmod(i, 16)
                valid = (abs(row - y) <= 1) & (abs(col - x) <= 1)
                if folded:
                    valid &= row // 8 == y // 8
                expected.append(max(0.0, 1.0 - np.max(bank.vectors[valid] @ q)))
            np.testing.assert_allclose(
                bank.distance(self.x[-1], folded).ravel(), expected, atol=2e-7
            )

    def test_foreground_from_four_normals(self):
        tiles = np.full((4, 224, 224), 190, np.uint8)
        tiles[0, 105, 0] = 0
        tiles[3, 112, 14] = 30
        fg = foreground([Image.fromarray(a) for a in tiles])
        self.assertEqual(fg.sum(), 2)
        self.assertTrue(fg[7, 0] and fg[8, 1])
        with self.assertRaises(ValueError):
            foreground([Image.fromarray(tiles[1])] * 4)

    def test_profiles_and_calibration(self):
        cuts = calibrate(np.arange(64))
        np.testing.assert_array_equal(cuts, [7, 60])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.npz"
            bank = Bank(np.ones((512, 384), np.float32), np.full(256, 2, np.uint8))
            np.savez(
                path,
                thresholds=cuts,
                vectors=bank.vectors,
                counts=bank.counts,
                category="screw",
                model_sha256="abc",
            )
            loaded, _, active = load_profile(path, "screw", "abc")
            self.assertTrue(active.all())
            np.testing.assert_array_equal(loaded.vectors, bank.vectors)
            for name, sha in [("capsule", "abc"), ("screw", "xyz")]:
                with self.assertRaises(ValueError):
                    load_profile(path, name, sha)

    def test_paired_interval_preserves_seed_and_handles_ties(self):
        positive = np.array([False, True, True, False])
        tied = np.full((3, 4), 0.5)
        perfect = np.tile([0.0, 1.0, 1.0, 0.0], (3, 1))
        np.testing.assert_allclose(
            paired_interval(tied, perfect, positive, ~positive, 100), [0.5] * 3
        )
        perfect[0] = 1.0 - perfect[0]
        np.testing.assert_allclose(
            paired_interval(tied, perfect, positive, ~positive, 100), [1 / 6] * 3
        )

    def test_compaction_preserves_only_reachable_support(self):
        active = np.zeros((16, 16), dtype=bool)
        active[7, 15] = active[0, 0] = True
        for folded in (False, True):
            for policy, k in (("full", 4), ("adaptive", 2)):
                b = allocate(self.x[:4], policy, k)
                compact = b.compact(active, folded)
                self.assertLess(compact.nbytes, b.nbytes)
                self.assertTrue(compact.counts[6 * 16 + 14])
                self.assertEqual(compact.counts[8 * 16 + 15] > 0, not folded)
                np.testing.assert_array_equal(
                    compact.distance(self.x[4], folded) * active,
                    b.distance(self.x[4], folded) * active,
                )
                with self.assertRaises(ValueError):
                    compact.compact(~active, folded)
        with self.assertRaises(ValueError):
            b.compact(np.zeros_like(active), True)
