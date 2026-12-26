"""Per-product normal-only PCA reference for the Pi Small six-block backbone."""

from dataclasses import dataclass, replace

import numpy as np

from edgead.models import Detector, _fit_pca

AUGMENT = ("dim_fit", "light_fit", "soft_fit")
# Each experiment changes one or both of two factors relative to the original.
RECIPES = {
    "baseline": (False, False),
    "augment": (True, False),
    "unit": (False, True),
    "augment_unit": (True, True),
}
# Only use the project's interpolation and image-score code here. Inputs are
# real DINOv2 features, already extracted on the Pi, never demo descriptors.
POST = Detector("subspace", "demo", 224)


def prepare(values, unit):
    if not unit:
        return values
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norm, 1e-12)


@dataclass(frozen=True)
class Reference:
    category: str
    recipe: str
    seed: int
    model_sha256: str
    mean: np.ndarray
    basis: np.ndarray
    threshold: float
    stress_calibration: bool = False

    def predict(self, features):
        x = prepare(features, RECIPES[self.recipe][1]) - self.mean
        delta = x - (x @ self.basis) @ self.basis.T
        residual = np.einsum("ij,ij->i", delta, delta).reshape(16, 16)
        score, _ = POST._postprocess(residual, (224, 224))
        if not np.isfinite(score) or not np.isfinite(residual).all():
            raise ValueError("Invalid anomaly result")
        return score, residual

    def save(self, path):
        np.savez(
            path,
            category=self.category,
            recipe=self.recipe,
            seed=self.seed,
            model_sha256=self.model_sha256,
            mean=self.mean,
            basis=self.basis,
            threshold=self.threshold,
            stress_calibration=self.stress_calibration,
        )

    @classmethod
    def load(cls, path, category, model_sha256):
        with np.load(path, allow_pickle=False) as data:
            if str(data["category"]) != category or str(data["model_sha256"]) != model_sha256:
                raise ValueError("Reference does not match the product or backbone")
            mean, basis, threshold = data["mean"], data["basis"], float(data["threshold"])
            recipe = str(data["recipe"])
            if (
                recipe not in RECIPES
                or mean.shape != (384,)
                or basis.shape != (384, 64)
                or not np.isfinite(threshold)
                or threshold < 0
                or not np.isfinite(mean).all()
                or not np.isfinite(basis).all()
            ):
                raise ValueError("Corrupt reference")
            return cls(
                category,
                recipe,
                int(data["seed"]),
                model_sha256,
                mean,
                basis,
                threshold,
                bool(data.get("stress_calibration", False)),
            )


def fit(lookup, split, category, recipe, seed, model_sha256):
    augmented, unit = RECIPES[recipe]
    normals, calibration = split["fit"], split["calibration"]
    if (
        len(normals) != 4
        or len(calibration) != 8
        or len(set(normals + calibration)) != 12
        or not all(k.startswith("train/good/") for k in normals + calibration)
    ):
        raise ValueError("Expected four fit and eight disjoint calibration normals")
    fit_ids = list(normals)
    if augmented:
        fit_ids += [mode + "/" + k for k in normals for mode in AUGMENT]
    samples = prepare(np.concatenate([lookup[k] for k in fit_ids]), unit)
    mean, basis = _fit_pca(samples, rank=64)
    if basis.shape != (384, 64):
        raise ValueError("Insufficient independent training features")
    ref = Reference(category, recipe, seed, model_sha256, mean, basis, 0.0)
    scores = [ref.predict(lookup[k])[0] for k in calibration]
    cutoff = float(np.quantile(scores, 0.95, method="higher"))
    return Reference(category, recipe, seed, model_sha256, mean, basis, cutoff)


def calibrate_stress(ref, lookup, calibration):
    """Hold the PCA fixed. Keep one worst score per independent calibration image."""
    if len(set(calibration)) != 8 or len(calibration) != 8:
        raise ValueError("Expected eight independent calibration images")
    peaks = []
    for key in calibration:
        variants = [key, *(mode + "/" + key for mode in AUGMENT)]
        peaks.append(max(ref.predict(lookup[v])[0] for v in variants))
    cutoff = float(np.quantile(peaks, 0.95, method="higher"))
    return replace(ref, threshold=cutoff, stress_calibration=True)
