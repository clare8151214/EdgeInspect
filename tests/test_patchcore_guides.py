"""Teacher-guided sampling must keep the deployed vectors at the teacher's positions."""

from unittest import TestCase

import numpy as np

from edgead.backbones import PatchFeatures
from edgead.models import Detector


class PatchCoreGuidesTest(TestCase):
    def test_teacher_selects_positions_only(self):
        rng = np.random.default_rng(11)
        guides = rng.normal(size=(32, 160)).astype(np.float32)
        # The first coordinate identifies each position in both feature spaces.
        guides[:, 0] = np.arange(32)
        deployed = rng.normal(size=(32, 40)).astype(np.float32)
        grid = (4, 4)
        inputs = [PatchFeatures(x, grid) for x in np.split(deployed, 2)]
        teacher = [PatchFeatures(x, grid) for x in np.split(guides, 2)]
        model = Detector("patchcore", "demo", 224, coreset=0.25, seed=11)
        model.fit_features(teacher)
        positions = model._reference[:, 0].astype(int)
        model.fit_features(inputs, coreset_guides=teacher)
        np.testing.assert_array_equal(model._reference, deployed[positions])
        with self.assertRaises(ValueError):
            model.fit_features(inputs, coreset_guides=[PatchFeatures(guides, (4, 8))])
