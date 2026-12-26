"""Translation, coordinate propagation, panel and paired-bottle regressions."""

import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image

from experiments.pi_registration.align import align_bottle, translate
from experiments.pi_registration.bottle import OFFSETS, shifted
from experiments.pi_registration.evaluate import restore_panels
from experiments.pi_registration.juice import JuiceReference
from experiments.pi_registration.screw import panels, unit, local_distance
from experiments.pi_robustness.features import change


class RegistrationTest(TestCase):
    def test_bottle_displacement_recovered_without_wrapping(self):
        yy, xx = np.ogrid[:224, :224]
        for cx in (111.5, 112.0):
            rgb = np.full((224, 224, 3), 245, dtype=np.uint8)
            rgb[(xx - cx) ** 2 + (yy - 112) ** 2 < 99**2] = 45
            rgb[51:58, 91:98] = 175
            reference = align_bottle(rgb)
            self.assertFalse(reference.review)
            np.testing.assert_array_equal(shifted(rgb, 5, 3), change(rgb, "shift"))
            for dx, dy in ((5, 3), *OFFSETS):
                obs = align_bottle(shifted(rgb, dx, dy))
                self.assertEqual((obs.dx - reference.dx, obs.dy - reference.dy), (dx, dy))
                np.testing.assert_array_equal(obs.image, reference.image)
        marker = np.zeros((224, 224), np.float32)
        marker[20, 10] = 1
        marker[223, 223] = 1
        back = translate(marker, 5, 3, 0.0)
        self.assertEqual(back[23, 15], 1.0)
        self.assertEqual(back.sum(), 1.0)

    def test_uncertain_pose_requests_review(self):
        blank = np.full((224, 224, 3), 245, dtype=np.uint8)
        self.assertTrue(align_bottle(blank).review)
        with self.assertRaises(ValueError):
            panels(Image.fromarray(blank))
        yy, xx = np.ogrid[:224, :224]
        blank[(xx - 123) ** 2 + (yy - 112) ** 2 < 97**2] = 10
        self.assertTrue(align_bottle(blank).review)

    def test_panel_sensor_coordinates_and_seam(self):
        geometry = [[[1.0, 0, 0], [0, 1.0, 0]], [[1.0, 0, 0], [0, 1.0, 112.0]]]
        heat = np.ones((224, 224), np.float32)
        heat[112:] = 2.0
        original, covered = restore_panels(heat, geometry, (224, 224))
        self.assertTrue(covered.all())
        self.assertTrue((original[:64] == 1).all())
        self.assertTrue((original[64:] == 2).all())
        ref = np.zeros((4, 256, 2), np.float32)
        ref[:, :, 0] = 1.0
        ref[:, 128:, 0] = 0.0
        ref[:, 128:, 1] = 1.0
        query = ref[0].copy()
        query[127] = [0.0, 1.0]
        self.assertEqual(local_distance(query, unit(ref), True)[7, 15], 1.0)
        self.assertEqual(local_distance(query, unit(ref), False)[7, 15], 0.0)

    def test_match_type_and_label_to_same_example(self):
        rng = np.random.default_rng(17)

        def sample(value):
            return dict(
                liquid=np.full(6, value),
                neck=np.full((25, 3), value),
                icon=rng.normal(size=(30, 48)),
                text=rng.normal(size=(26, 72)),
            )

        a, b = sample(0.0), sample(1.0)
        mixed = dict(a, icon=b["icon"])
        keys = [f"train/good/{i}.png" for i in range(3)]
        lookup = dict(zip(keys, (a, b, a)))
        ref = JuiceReference.fit(lookup, keys[:2], keys[2:])
        self.assertLess(ref.predict(a)[0], 1e-5)
        self.assertGreater(ref.predict(mixed)[0], 0.5)
        with self.assertRaises(ValueError):
            JuiceReference.fit(lookup, keys, keys[:1])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "logic.npz"
            ref.save(dest)
            self.assertEqual(ref.predict(mixed), JuiceReference.load(dest).predict(mixed))
