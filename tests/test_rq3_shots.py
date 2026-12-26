"""Regression checks for RQ3 shot allocation and normal-only calibration."""

from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from PIL import Image

from experiments.pi_registration.screw import local_distance, unit
from experiments.rq3.bank import BUDGETS, TILES, allocate_tiles, foreground, reachable
from experiments.rq3.calibration import (
    RULES,
    conformal_limit,
    fit_limit,
    limits,
    raw_cutoff,
    scale,
    triage,
)
from experiments.rq3.evaluate_shots import resample
from experiments.rq3.fit import validate
from experiments.rq3.holdout import unused
from experiments.rq3.score import load_profile
from experiments.rq3.shots import load_calibrated


class TestCalibration(TestCase):
    def test_review_is_never_an_automatic_hit(self):
        alarms, review = triage(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 1.0, 3.0, 3.0]), 2.0)
        np.testing.assert_array_equal(alarms, [False, False, False, True])
        np.testing.assert_array_equal(review, [False, True, True, False])

    def test_orders_and_small_n(self):
        y = np.arange(1.0, 65.0)
        cut = limits(y, np.ones_like(y))
        self.assertEqual(cut["legacy8"], 8)
        self.assertEqual(cut["legacy64"], 61)
        self.assertEqual(cut["conformal64"], 62)
        self.assertEqual(cut["adaptive64"], 62)
        self.assertEqual(conformal_limit(y[:19]), 19)
        with self.assertRaises(ValueError):
            conformal_limit(y[:8])
        # The 8-normal estimator must ignore later normals.
        y[8:] *= 1000
        changed = limits(y, np.ones_like(y))
        for rule in ("legacy8", "log8", "adaptive8"):
            self.assertEqual(changed[rule], cut[rule])
        for invalid in (y[:7], y[:9], np.array([np.nan] * 8), -y[:8]):
            with self.assertRaises(ValueError):
                fit_limit("adaptive8", invalid, np.ones_like(invalid))

    def test_eight_image_fit_is_independent(self):
        cut = limits(np.ones(8), np.ones(8))
        self.assertEqual(set(cut), {"legacy8", "log8", "adaptive8"})
        with TemporaryDirectory() as root:
            files = [Path(root) / f"{i}.png" for i in range(9)]
            for i, path in enumerate(files):
                path.write_bytes(bytes([i]))
            args = Namespace(
                fit=files[:1],
                normals=files[1:],
                layout="tile",
                policy="adaptive",
                percent=50,
                out=Path(root) / "new.npz",
            )
            validate(args)
            args.normals[0].write_bytes(files[0].read_bytes())
            with self.assertRaises(ValueError):
                validate(args)

    def test_predictive_limit_and_image_scale(self):
        y = np.exp(np.arange(8.0))
        expected = np.exp(3.5 + 1.89457860509 * np.sqrt(1.125 * 6))
        self.assertAlmostEqual(fit_limit("log8", y, np.ones(8)), expected, places=7)
        cut = fit_limit("adaptive8", y, np.full(8, 2.0))
        np.testing.assert_allclose(
            raw_cutoff("adaptive8", cut, np.array([2.0, 4.0])), [expected, 2 * expected]
        )
        active = np.zeros((16, 16), bool)
        active[:8] = True
        m = np.full((2, 16, 16), 0.25)
        m[:, 8:] = 0
        m[1, 0, 0] = 2.0
        np.testing.assert_array_equal(scale(m, active), [0.5, 0.5])
        self.assertGreater(scale(m[0] * 0, active), 0)
        with self.assertRaises(ValueError):
            scale(m, ~np.ones_like(active))

    def test_resampling_and_disjoint_holdout(self):
        cal = np.stack([np.linspace(0.1, 0.5, 64), np.ones(64)])
        first = list(resample(cal, cal[:, :10], 20))
        self.assertEqual(first, list(resample(cal, cal[:, :10], 20)))
        with TemporaryDirectory() as root:
            base = Path(root)
            (base / "train/good").mkdir(parents=True)
            images = [f"train/good/{i}.png" for i in range(6)]
            for key in images:
                (base / key).touch()
            groups = {
                "11": dict(fit=images[:1], calibration=images[1:3]),
                "22": dict(fit=images[2:4], calibration=images[4:5]),
            }
            self.assertEqual(unused(base, groups), images[5:])


class TestShotBudgets(TestCase):
    def setUp(self):
        self.x = np.random.default_rng(11).standard_normal((5, 256, 8)).astype(np.float32)

    def test_quota_and_candidate_membership(self):
        for shots in (1, 2, 4):
            x = self.x[:shots]
            normal = unit(x)
            for policy, percent in BUDGETS:
                bank = allocate_tiles(x, policy, percent)
                self.assertEqual(len(bank.vectors), 256 * shots * percent // 100)
                quota = bank.counts[TILES].sum(axis=1)
                if policy == "uniform":
                    self.assertTrue(np.all(quota == 4 * shots * percent // 100))
                self.assertGreaterEqual(quota.min(), 1)
                self.assertLessEqual(bank.counts.max(), shots)
                match = np.all(normal[:, bank.positions] == bank.vectors, axis=-1)
                self.assertTrue(match.any(axis=0).all())
                self.assertEqual(len(np.unique(bank.vectors, axis=0)), len(bank.vectors))
                for folded in (False, True):
                    self.assertTrue(reachable((bank.counts > 0).reshape(16, 16), folded).all())
                    if policy == "full":
                        np.testing.assert_array_equal(
                            bank.distance(self.x[-1], folded),
                            local_distance(self.x[-1], normal, folded),
                        )
        with self.assertRaises(ValueError):
            allocate_tiles(self.x[:3], "adaptive", 50)

    def test_one_shot_ties_and_foreground(self):
        fit = self.x[:1].copy()
        fit[:, 128:] = fit[:, 128:129]
        bank = allocate_tiles(fit, "adaptive", 50)
        self.assertGreater(bank.counts[:128].sum(), bank.counts[128:].sum())
        tiles = [np.full((224, 224), 190, np.uint8) for _ in range(2)]
        tiles[0][0, 0] = 0
        tiles[1][45, 45] = 0
        for n in (1, 2):
            self.assertEqual(foreground([Image.fromarray(t) for t in tiles[:n]]).sum(), n)

    def test_sparse_profile_and_original_rejection(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "profile.npz"
            counts = np.zeros(256, np.uint8)
            counts[TILES[:, :2]] = 1
            fields = dict(
                shots=1,
                layout="tile",
                policy="adaptive",
                percent=50,
                category="screw",
                model_sha256="xyz",
                vectors=np.ones((128, 384), np.float32),
                counts=counts,
                active=np.ones((16, 16), bool),
                rules=RULES,
                limits=np.arange(len(RULES), dtype=float),
            )
            np.savez(path, **fields)
            ref, cuts, active = load_calibrated(path, "screw", "xyz")
            self.assertTrue(active.all())
            self.assertEqual(cuts["adaptive8"], RULES.index("adaptive8"))
            self.assertEqual(len(ref.vectors), 128)
            with self.assertRaises(ValueError):
                load_profile(path, "screw", "xyz")
            with self.assertRaises(ValueError):
                load_calibrated(path, "capsule", "xyz")
            counts[TILES[0]] = 0
            counts[TILES[1]] = 1
            np.savez(path, **fields)
            with self.assertRaises(ValueError):
                load_calibrated(path, "screw", "xyz")
