"""Checks for native-device comparison and shared stress inputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from experiments.transfer_fp32.pack import prepare, perturb
from experiments.transfer_fp32.summarize import check_paired
from firmware.subspace_s3.export import tensor
from firmware.subspace_s3.validate_transfer import prepare as prepare_quantized


class TransferFP32Test(unittest.TestCase):
    def test_same_stress_inputs_as_quantized_experiment(self):
        rng = np.random.default_rng(11)
        source = Image.fromarray(rng.integers(0, 256, (397, 288, 3), dtype=np.uint8))
        rgb = np.array(source.resize((224, 224), Image.Resampling.BICUBIC))
        original = rgb.copy()
        for name in ("bright", "dark", "blur"):
            sent = tensor(Image.fromarray(perturb(rgb, name)))
            self.assertTrue(torch.equal(sent, prepare_quantized(source, name)))
        np.testing.assert_array_equal(rgb, original)

    def test_frozen_pca_uses_only_training_normals(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            for split, count in [("train/good", 18), ("test/good", 1), ("test/crack", 1)]:
                dest = base / "bottle" / split
                dest.mkdir(parents=True)
                for n in range(count):
                    Image.new("RGB", (12, 9), (n, 1, 0)).save(dest / f"{n}.png")
            prepare(base, "bottle", base)
            with np.load(base / "bottle.npz") as data:
                keys = data["ids"].tolist()
                self.assertEqual(len(set(keys)), 18 + 2 * 4)
                self.assertEqual(data["images"].shape, (26, 224, 224, 3))
                for split in json.loads(str(data["splits"])).values():
                    fit, cal = split["fit"], split["calibration"]
                    self.assertEqual((len(fit), len(cal), len(set(fit + cal))), (4, 8, 12))
                    self.assertTrue(all(k.startswith("train/good/") for k in fit + cal))

    def test_reject_different_inputs_or_predictions(self):
        meta = dict(inputs_sha256="a", model_sha256="b", splits={}, source_seed=11, dtype="fp32")
        devices = {"gpu": meta, "pi": meta.copy()}
        raw = {"gpu": {("a", "original"): 0}, "pi": {("a", "original"): 0}}
        check_paired(devices, raw)
        for key in meta:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_paired(dict(devices, pi={**meta, key: None}), raw)
        with self.assertRaisesRegex(ValueError, "image"):
            check_paired(devices, dict(raw, pi={}))


if __name__ == "__main__":
    unittest.main()
