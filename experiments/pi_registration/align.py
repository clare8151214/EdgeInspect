"""Integer translation for the overhead bottle on a bright, uniform field."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Alignment:
    image: np.ndarray
    dx: int
    dy: int
    review: bool


def translate(array, dx, dy, fill):
    """Translate without wraparound. Positive offsets are right and down."""
    if not dx and not dy:
        return array
    h, w = array.shape[:2]
    out = np.empty_like(array)
    out[...] = fill
    if abs(dx) < w and abs(dy) < h:
        out[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)] = array[
            max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)
        ]
    return out


def midpoints(mask):
    left = mask.argmax(axis=1)
    right = mask.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)
    valid = (right - left >= 112) & (left > 0) & (right < 223)
    return (left[valid] + right[valid]) * 0.5


def align_bottle(rgb):
    """Use only the observed silhouette. Output is always in 224 px model space."""
    if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 224x224 RGB bytes")
    # Estimate the light background using four corner regions outside the ring.
    corners = rgb[np.r_[0:16, 208:224]][:, np.r_[0:16, 208:224]].reshape(-1, 3)
    bg = np.median(corners, axis=0).astype(np.uint8)
    mask = rgb.sum(axis=2, dtype=np.uint16) < 0.85 * float(bg.sum())
    if not 0.48 <= mask.mean() <= 0.75:
        return Alignment(rgb, 0, 0, True)
    offsets = []
    for chords in (midpoints(mask), midpoints(mask.T)):
        if len(chords) < 80:
            return Alignment(rgb, 0, 0, True)
        center = np.median(chords)
        if np.median(np.abs(chords - center)) > 2:
            return Alignment(rgb, 0, 0, True)
        # Half-up keeps integer translations equivariant even at half-pixel ties.
        offsets.append(int(np.floor(center + 0.5)) - 112)
    dx, dy = offsets
    if max(abs(dx), abs(dy)) > 8:
        return Alignment(rgb, 0, 0, True)
    return Alignment(translate(rgb, -dx, -dy, bg), dx, dy, False)
