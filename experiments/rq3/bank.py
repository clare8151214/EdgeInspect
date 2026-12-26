"""Normal-only spatial allocation for a fixed-size local cosine memory bank."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.ndimage import maximum_filter

from experiments.pi_registration.screw import unit


def _order(normal):
    """Order each position by medoid, then farthest from the kept set."""
    n = normal.shape[1]
    distances = np.maximum(0.0, 1.0 - normal @ normal.transpose(0, 2, 1))
    p = np.arange(len(normal))
    distances[:, np.arange(n), np.arange(n)] = 0
    # Normalization can leave 1 - dot(x, x) slightly positive. Duplicates
    # cannot improve coverage and must tie even across different locations.
    for i in range(n):
        for j in range(i):
            same = np.all(normal[:, i] == normal[:, j], axis=1)
            distances[same, i, j] = distances[same, j, i] = 0
    order = np.empty((len(p), n), dtype=np.intp)
    order[:, 0] = distances.sum(axis=2).argmin(axis=1)
    nearest = distances[p, order[:, 0]].copy()
    gains = np.empty((len(p), n - 1), dtype=normal.dtype)
    for j in range(n - 1):
        nearest[p, order[:, j]] = -1
        pick = nearest.argmax(axis=1)
        order[:, j + 1] = pick
        gains[:, j] = nearest[p, pick]
        np.minimum(nearest, distances[p, pick], out=nearest)
    return order, gains


def _selection(normal, policy, budget):
    """Choose the same representatives within a region for a given quota."""
    groups, candidates = normal.shape[:2]
    order, gaps = _order(normal)
    quota = np.full(groups, budget, dtype=np.uint8)
    if policy == "adaptive":
        # Gaps never increase. Break ties by round, then by region index.
        extra = groups * (budget - 1)
        picks = np.argsort(-gaps.T.ravel(), kind="stable")[:extra]
        quota = (1 + np.bincount(picks % groups, minlength=groups)).astype(np.uint8)
    region, rank = np.nonzero(np.arange(candidates) < quota[:, None])
    return region, order[region, rank], quota


def allocate(features, policy, per_cell):
    """Return a packed bank. All policies share selection order within each cell."""
    if features.ndim != 3 or features.shape[:2] != (4, 256) or features.dtype != np.float32:
        raise ValueError("Expected four FP32 grids of 256 patches")
    if not np.isfinite(features).all() or np.any(np.linalg.norm(features, axis=-1) < 1e-12):
        raise ValueError("Invalid features")
    if (policy, per_cell) not in CONFIGS:
        raise ValueError("Unknown allocation")
    normal = unit(features).transpose(1, 0, 2)
    if policy == "full":
        counts = np.full(256, per_cell, dtype=np.uint8)
        return Bank(normal.copy().reshape(-1, features.shape[-1]), counts)
    cells, samples, counts = _selection(normal, policy, per_cell)
    return Bank(normal[cells, samples], counts)


CONFIGS = (("full", 4), ("uniform", 2), ("adaptive", 2), ("uniform", 3), ("adaptive", 3))


@dataclass
class Bank:
    vectors: np.ndarray
    counts: np.ndarray

    def __post_init__(self):
        if (
            self.counts.shape != (256,)
            or self.counts.dtype != np.uint8
            or not self.counts.any()
            or self.counts.max() > 4
            or self.vectors.ndim != 2
            or self.vectors.shape[0] != self.counts.sum()
            or self.vectors.dtype != np.float32
            or not np.isfinite(self.vectors).all()
        ):
            raise ValueError("Invalid bank layout")

    @property
    def nbytes(self):
        return self.vectors.nbytes + self.counts.nbytes

    @cached_property
    def positions(self):
        return np.repeat(np.arange(256), self.counts)

    def compact(self, active, folded):
        """Drop only cells unreachable by any active query within the 3x3 search."""
        keep = reachable(active, folded)
        if not self.counts[keep].all():
            raise ValueError("Missing a reachable cell")
        return Bank(self.vectors[keep[self.positions]], self.counts * keep)

    def distance(self, query, folded):
        """Max cosine over the original 3x3 support, respecting screw panel seams."""
        if query.shape != (256, self.vectors.shape[1]) or not np.isfinite(query).all():
            raise ValueError("Invalid query grid")
        height = 8 if folded else 16
        grid = unit(query).reshape(-1, height, 16, query.shape[1])
        best = np.full(256, -1.0, dtype=np.float32)
        # Visit neighboring queries for each kept reference. Invalid neighbors
        # are clipped WITHIN each panel, repeating only already eligible pairs.
        panel, off = np.divmod(self.positions, height * 16)
        y, x = np.divmod(off, 16)
        for dy in (-1, 0, 1):
            row = (y + dy).clip(0, height - 1)
            for dx in (-1, 0, 1):
                col = (x + dx).clip(0, 15)
                idx = (panel * height + row) * 16 + col
                sim = np.einsum("ij,ij->i", self.vectors, grid[panel, row, col])
                np.maximum.at(best, idx, sim)
        return np.maximum(0.0, 1.0 - best.reshape(16, 16))


def foreground(tiles):
    """Union of dark patches in the fit images, in the same 224 px layout."""
    gray = np.stack([np.asarray(image.convert("L")) for image in tiles])
    if len(gray) not in (1, 2, 4) or gray.shape[1:] != (224, 224):
        raise ValueError("Expected 1, 2 or 4 normal 224px images")
    dark = gray < 0.65 * np.median(gray, axis=(1, 2), keepdims=True)
    active = dark.reshape(len(gray), 16, 14, 16, 14).any(axis=(0, 2, 4))
    if not active.any():
        raise ValueError("No dark product found in normal examples")
    return active


def reachable(active, folded):
    if active.shape != (16, 16) or active.dtype != np.bool_ or not active.any():
        raise ValueError("Expected active 16x16 mask")
    panels = active.reshape(-1, 8 if folded else 16, 16)
    return maximum_filter(panels, size=(1, 3, 3), mode="constant", cval=0).ravel()


# A query can always reach the other three cells of its tile, even at a panel edge.
TILES = np.arange(256).reshape(8, 2, 8, 2).transpose(0, 2, 1, 3).reshape(64, 4)
BUDGETS = (("full", 100), ("uniform", 50), ("adaptive", 50), ("uniform", 75), ("adaptive", 75))


def allocate_tiles(features, policy, percent):
    """Share capacity across 2x2 tiles, including when only one normal is available."""
    shots = len(features)
    if (
        shots not in (1, 2, 4)
        or features.ndim != 3
        or features.shape[1] != 256
        or features.dtype != np.float32
        or not np.isfinite(features).all()
        or np.any(np.linalg.norm(features, axis=-1) < 1e-12)
        or (policy, percent) not in BUDGETS
    ):
        raise ValueError("Expected 1, 2 or 4 normal grids and a valid tile budget")
    normal = unit(features).transpose(1, 0, 2)
    dim = features.shape[2]
    if policy == "full":
        return Bank(normal.copy().reshape(-1, dim), np.full(256, shots, np.uint8))
    candidates = normal[TILES].reshape(len(TILES), 4 * shots, dim)
    tile, chosen, _ = _selection(candidates, policy, 4 * shots * percent // 100)
    offset, sample = np.divmod(chosen, shots)
    cell = TILES[tile, offset]
    packed = np.argsort(cell, kind="stable")
    counts = np.bincount(cell, minlength=256).astype(np.uint8)
    return Bank(normal[cell[packed], sample[packed]], counts)
