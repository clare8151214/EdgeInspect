"""Extend four-shot normal references to 16 without changing the calibration or test sets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from edgead.data import fewshot_split, load_image


def pack(source, loco, out):
    with np.load(source, allow_pickle=False) as d:
        images = dict(zip(d["ids"].tolist(), d["images"], strict=True))
        splits = json.loads(str(d["splits"]))
    base = loco / "juice_bottle"
    for s, small in splits.items():
        split = fewshot_split(loco, "juice_bottle", 16, int(s))
        fit = [p.relative_to(base).as_posix() for p in split.fit]
        cal = [p.relative_to(base).as_posix() for p in split.calibration]
        if cal != small["calibration"] or fit[:4] != small["fit"] or set(cal) & set(fit):
            raise ValueError("Unexpected split")
        small["fit16"] = fit
        for k in fit:
            if k not in images:
                images[k] = np.array(
                    load_image(base / k).resize((224, 224), Image.Resampling.BICUBIC)
                )
    np.savez(
        out,
        ids=list(images),
        images=np.stack(list(images.values())),
        splits=json.dumps(splits),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("input", "loco", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    args = p.parse_args()
    pack(args.input, args.loco, args.out)
