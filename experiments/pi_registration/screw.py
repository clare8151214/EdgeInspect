"""Align a screw, then stack two overlapping magnified sections in a single DINO input."""

import numpy as np
from PIL import Image


def pose(image):
    """Estimate head-to-tip direction and extent from the dark silhouette."""
    grey = np.asarray(image.convert("L").resize((224, 224), Image.Resampling.BILINEAR))
    y, x = np.where(grey < 0.65 * np.median(grey))
    if not 1200 < len(y) < 14000:
        raise ValueError("Uncertain screw silhouette")
    xy = np.column_stack((x + 0.5, y + 0.5))
    center = xy.mean(axis=0)
    spread, axes = np.linalg.eigh(np.cov(xy.T))
    if spread[1] < 4 * spread[0]:
        raise ValueError("Screw axis is ambiguous")
    along = axes[:, 1]
    across = np.array([-along[1], along[0]])
    u = (xy - center) @ along
    v = (xy - center) @ across
    low, high = np.percentile(u, [0.2, 99.8])
    length = high - low
    ends = [v[u < low + 0.21 * length], v[u > high - 0.21 * length]]
    widths = [np.ptp(np.percentile(end, [2, 98])) for end in ends]
    origin = center + ((low + high) / 2) * along + np.median(v) * across
    if widths[1] > widths[0]:
        along = -along
    if not 140 <= length <= 222:
        raise ValueError("Unexpected screw scale")
    return origin, along, length


def panels(image):
    origin, direction, length = pose(image)
    across = np.array([-direction[1], direction[0]])
    step = length * 0.76 / 224
    # Sample from the native image, never upscale the 224 px pose preview.
    canvas = Image.new("RGB", (224, 224))
    transforms = []
    for i, offset in enumerate((-0.21, 0.21)):
        start = origin + offset * length * direction - (112 * direction + 56 * across) * step
        matrix = np.column_stack([step * direction, step * across, start])
        matrix *= np.array(image.size)[:, None] / 224
        tile = image.transform(
            (224, 112),
            Image.Transform.AFFINE,
            matrix.ravel(),
            Image.Resampling.BICUBIC,
            fillcolor=(185, 185, 185),
        )
        canvas.paste(tile, (0, 112 * i))
        transforms.append(matrix)
    return canvas, np.array(transforms)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def local_distance(query, bank, folded):
    """Nearest unit feature among four examples within one cell, respecting panel seams."""
    sections = 2 if folded else 1
    height = 16 // sections
    grid = unit(query).reshape(sections, height, 16, -1)
    refs = bank.reshape(len(bank), sections, height, 16, -1)
    padded = np.pad(refs, ((0, 0), (0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    sim = np.full((sections, height, 16), -1, dtype=np.float32)
    for y in range(3):
        for x in range(3):
            dot = np.einsum("shwd,nshwd->nshw", grid, padded[:, :, y : y + height, x : x + 16])
            np.maximum(sim, dot.max(axis=0), out=sim)
    return np.maximum(0.0, 1.0 - sim.reshape(16, 16))
