"""Prepare identical, unnormalized RGB inputs for the GPU and Raspberry Pi."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from edgead.data import fewshot_split, load_image

CATEGORIES = ("bottle", "juice_bottle", "metal_nut", "screw", "capsule")


def perturb(rgb, condition):
    """Match the W4A8 evaluation's conditions at the model input resolution."""
    raw = rgb.astype(np.float32)
    if condition == "blur":
        raw = gaussian_filter(raw, sigma=(1.2, 1.2, 0))
    else:
        raw *= {"dark": 0.8, "bright": 1.2}[condition]
    return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


def prepare(root, category, out):
    folder = root / category
    splits = {}
    paths = set()
    for seed in (11, 22, 33):
        split = fewshot_split(root, category, 4, seed)
        splits[str(seed)] = {
            name: [p.relative_to(folder).as_posix() for p in getattr(split, name)]
            for name in ("fit", "calibration")
        }
        paths.update(split.fit + split.calibration)
    if category == "bottle":
        paths.update((folder / "train/good").glob("*.png"))
    paths.update((folder / "validation/good").glob("*.png"))
    paths.update((folder / "test").glob("*/*.png"))
    ids, data, source = [], [], {}
    for path in sorted(paths):
        key = path.relative_to(folder).as_posix()
        im = load_image(path)
        source[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        ids.append(key)
        rgb = np.array(im.resize((224, 224), Image.Resampling.BICUBIC))
        data.append(rgb)
        if category == "bottle" and key.startswith("test/"):
            for tag in ("dark", "bright", "blur"):
                ids.append(tag + "/" + key)
                data.append(perturb(rgb, tag))
    if not any(p.startswith("test/") for p in ids):
        raise ValueError(f"Missing test split: {folder}")
    out.mkdir(exist_ok=True, parents=True)
    np.savez(
        out / f"{category}.npz",
        images=np.stack(data),
        ids=ids,
        splits=json.dumps(splits),
        source=json.dumps(source),
    )
    print(category, len(ids), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ad", "loco", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    for category in CATEGORIES:
        prepare(args.loco if category == "juice_bottle" else args.ad, category, args.out)
