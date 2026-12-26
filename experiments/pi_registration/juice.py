"""Normal-only joint checks for fixed-view LOCO juice bottle packaging."""

from dataclasses import dataclass

import numpy as np


def centered(rgb):
    # Find the bottle axis from neck and body widths, not from the fruit icon.
    mask = rgb.max(2) > 35
    rows = mask[62:194]
    left = rows.argmax(axis=1)
    right = 223 - rows[:, ::-1].argmax(axis=1)
    ok = (right - left > 50) & (right - left < 150)
    cx = int(np.rint(np.median((left[ok] + right[ok]) * 0.5))) if ok.any() else 112
    cx = int(np.clip(cx, 72, 152))
    # Use the cap to remove small whole-bottle vertical shifts.
    top = np.flatnonzero(mask[:50, cx - 24 : cx + 24].sum(1) > 14)
    dy = int(np.clip(top[0] - 17, -6, 6)) if len(top) else 0
    return rgb[8 + dy : 216 + dy, cx - 72 : cx + 72]


def describe(rgb):
    x = centered(rgb).astype(np.float32)
    # Sample liquid above and below the upper label and the profile in the neck.
    upper = np.median(x[60:69, 61:83], axis=(0, 1))
    lower = np.median(x[139:152, 57:87], axis=(0, 1))
    neck = np.median(x[35:60, 61:83], axis=1)
    liquid = np.concatenate([upper, lower]) / 255.0
    # Dark strokes of the fruit pictogram and text on the light labels.
    plane = x[:, :, 0] * 0.45 + x[:, :, 1] * 0.45 + x[:, :, 2] * 0.10
    return dict(
        liquid=liquid, neck=neck / 255.0, icon=plane[97:127, 48:96], text=plane[161:187, 36:108]
    )


def normalize(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-6)


def template_similarity(region, templates, margin=5):
    patch = templates[:, margin:-margin, margin:-margin]
    search = np.lib.stride_tricks.sliding_window_view(region, patch.shape[1:])
    windows = normalize(search.reshape(-1, np.prod(patch.shape[1:])))
    references = normalize(patch.reshape(len(patch), -1))
    return np.max(windows @ references.T, axis=0)


@dataclass
class JuiceReference:
    templates: dict
    threshold: float

    def predict(self, obs):
        bank = self.templates
        color = np.sqrt(np.mean((bank["liquid"] - obs["liquid"]) ** 2, axis=1))
        level = np.sqrt(np.mean((bank["neck"] - obs["neck"]) ** 2, axis=(1, 2)))
        icon = 1 - template_similarity(obs["icon"], bank["icon"])
        text = 1 - template_similarity(obs["text"], bank["text"])
        # Match all components to the SAME normal example. Independent matches
        # could silently accept a legitimate fruit label attached to the wrong juice.
        distance = np.maximum.reduce([2 * color, level, icon, text])
        best = int(distance.argmin())
        return float(distance[best]), dict(
            nearest=best,
            color=float(color[best]),
            neck=float(level[best]),
            icon=float(icon[best]),
            text=float(text[best]),
        )

    @classmethod
    def fit(cls, lookup, examples, calibration):
        if len(set(examples + calibration)) != len(examples) + len(calibration) or not all(
            k.startswith("train/good/") for k in examples + calibration
        ):
            raise ValueError("Use disjoint training normals")
        bank = {name: np.stack([lookup[k][name] for k in examples]) for name in lookup[examples[0]]}
        ref = cls(bank, 0.0)
        ref.threshold = max(ref.predict(lookup[k])[0] for k in calibration)
        return ref

    def save(self, path):
        np.savez(path, threshold=self.threshold, **self.templates)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls({k: z[k] for k in ("liquid", "neck", "icon", "text")}, float(z["threshold"]))
