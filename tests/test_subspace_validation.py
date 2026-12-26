"""Data isolation, LOCO mask handling, and paired input preprocessing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from edgead.data import load_mask
from firmware.subspace_s3.export import tensor
from firmware.subspace_s3.serial_eval import input_rgb
from firmware.subspace_s3.validate_transfer import metrics, prepare, samples


class ValidationTest(unittest.TestCase):
    def test_rgb_gain_matches_desktop_and_uart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            rng = np.random.default_rng(11)
            im = Image.fromarray(rng.integers(0, 256, (301, 311, 3), dtype=np.uint8))
            im.save(path)
            before = path.read_bytes()
            for name, gain in (("clean", 1), ("bright", 1.2), ("dark", 0.8)):
                sent = Image.frombytes("RGB", (224, 224), input_rgb(path, gain))
                self.assertTrue(torch.equal(prepare(im, name), tensor(sent)))
            self.assertEqual(before, path.read_bytes())
            with self.assertRaises(ValueError):
                input_rgb(path, float("nan"))

    def test_load_ad_and_loco_masks_without_training_or_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for folder in ("train/good", "validation/good", "test/good", "test/issue"):
                path = base / folder
                path.mkdir(parents=True)
                Image.new("L", (5, 6)).save(path / "000.png")
            with self.assertRaisesRegex(ValueError, "Missing ground truth"):
                samples(base)
            masks = base / "ground_truth/issue/000"
            masks.mkdir(parents=True)
            for i in (0, 1):
                m = Image.new("L", (5, 6))
                m.putpixel((0, i), 250 - i)
                m.save(masks / f"{i:03d}.png")
            cases = samples(base)
            self.assertEqual(len(cases), 2)
            self.assertEqual(cases[0][1], [])
            paths = cases[1][1]
            self.assertEqual(len(paths), 2)
            union = np.logical_or.reduce([load_mask(p) for p in paths])
            self.assertEqual(int(union.sum()), 2)
            for path in paths:
                path.unlink()
            m.save(masks.parent / "000_mask.png")
            self.assertEqual(samples(base)[1][1], [masks.parent / "000_mask.png"])

    def test_threshold_and_normal_only(self):
        r = metrics([0, 0, 1, 1], [0.5, 0.55, 0.45, 0.6], 0.5)
        self.assertEqual([r[k] for k in ("tp", "fn", "fp", "tn")], [1, 1, 1, 1])
        normal = metrics([0, 0], [0.5, 0.55], 0.5)
        self.assertIsNone(normal["image_auroc"])
        self.assertEqual(normal["fp"], 1)
