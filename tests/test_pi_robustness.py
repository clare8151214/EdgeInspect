"""Alignment, isolation and deployment checks for the Pi robustness experiment."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from edgead.backbones import PatchFeatures
from edgead.models import Detector
from experiments.pi_robustness.features import change, jobs
from experiments.pi_robustness.head import AUGMENT, Reference, calibrate_stress, fit, prepare
from experiments.pi_robustness.summarize import aggregate


def split():
    keys = [f"train/good/{i:03d}.png" for i in range(12)]
    return {"fit": keys[:4], "calibration": keys[4:]}


class PiReferenceTest(TestCase):
    def test_transforms_only_use_fit_for_training(self):
        s = split()
        test = "test/good/000.png"
        keys = s["fit"] + s["calibration"] + [test]
        tasks = list(jobs(keys, {"11": s}, "bottle"))
        for key, mode in tasks:
            if mode in AUGMENT:
                self.assertIn(key, s["fit"])
        self.assertEqual(sum(m in AUGMENT for _, m in tasks), 12)
        self.assertEqual([m for k, m in tasks if k == test], [None, "warm", "shift"])
        self.assertTrue(all(m is None for k, m in tasks if k in s["calibration"]))

    def test_pixel_alignment_and_safe_normalization(self):
        x = np.zeros((224, 224, 3), dtype=np.uint8)
        x[7, 16] = (255, 10, 5)
        shifted = change(x, "shift")
        self.assertEqual(shifted[10, 21].tolist(), [255, 10, 5])
        mask = change(x[:, :, :1] > 0, "shift")
        np.testing.assert_array_equal(mask, shifted[:, :, :1] > 0)
        self.assertEqual(change(x, "warm")[7, 16].tolist(), [255, 10, 4])
        self.assertEqual(x[7, 16].tolist(), [255, 10, 5])
        empty = np.zeros((2, 384), np.float32)
        empty[1, 0] = 4.0
        unit = prepare(empty, True)
        self.assertFalse(np.isnan(unit).any())
        np.testing.assert_allclose(np.linalg.norm(unit, axis=-1), [0.0, 1.0])

    def test_no_overlap_allowed(self):
        s = split()
        s["calibration"][0] = s["fit"][0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            fit({}, s, "bottle", "baseline", 11, "weights")

    def test_reference_roundtrip_and_original_detector(self):
        rng = np.random.default_rng(2)
        s = split()
        data = {
            k: rng.standard_normal((256, 384), dtype=np.float32)
            for k in s["fit"] + s["calibration"]
        }
        ref = fit(data, s, "bottle", "baseline", 11, "weights")
        original = Detector("subspace", "demo", 224, rank=64)
        original.fit_features([PatchFeatures(data[k], (16, 16)) for k in s["fit"]])
        scores = [
            original.predict_features(PatchFeatures(data[k], (16, 16)), (224, 224)).score
            for k in s["calibration"]
        ]
        self.assertEqual(ref.threshold, max(scores))
        sample = data[s["calibration"][0]]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.npz"
            ref.save(path)
            loaded = Reference.load(path, "bottle", "weights")
            self.assertEqual(loaded.predict(sample)[0], scores[0])
            self.assertEqual(loaded.threshold, ref.threshold)
            with self.assertRaises(ValueError):
                Reference.load(path, "juice_bottle", "weights")
            with self.assertRaises(ValueError):
                Reference.load(path, "bottle", "different")

    def test_calibration_only_changes_threshold(self):
        cal = split()["calibration"]
        mean = np.zeros(384, np.float32)
        basis = np.eye(384, 64, dtype=np.float32)
        ref = Reference("bottle", "augment", 11, "weights", mean, basis, 0.0)
        original = np.zeros((256, 384), np.float32)
        changed = original.copy()
        changed[:, 90] = 2.0
        cache = {k: original for k in cal}
        cache.update({mode + "/" + k: original for mode in AUGMENT for k in cal})
        cache["soft_fit/" + cal[0]] = changed
        new_ref = calibrate_stress(ref, cache, cal)
        self.assertEqual(ref.threshold, 0.0)
        self.assertEqual(new_ref.threshold, 4.0)
        self.assertTrue(new_ref.stress_calibration)
        self.assertIs(new_ref.mean, ref.mean)
        self.assertIs(new_ref.basis, ref.basis)
        with self.assertRaises(ValueError):
            calibrate_stress(ref, cache, cal[:7] + cal[:1])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "new.npz"
            new_ref.save(path)
            loaded = Reference.load(path, "bottle", "weights")
            self.assertTrue(loaded.stress_calibration)
            self.assertEqual(loaded.threshold, 4.0)

    def test_no_auroc_for_normal_validation(self):
        row = dict(
            category="juice_bottle",
            condition="validation",
            recipe="augment",
            normals=54,
            defects=0,
            fp=3,
            fn=0,
            tp=0,
            image_auroc=None,
            pixel_auroc_128=None,
        )
        (r,) = aggregate([row])
        self.assertIsNone(r["image_auroc"])
        self.assertIsNone(r["recall"])
        self.assertAlmostEqual(r["fpr"], 3 / 54)
