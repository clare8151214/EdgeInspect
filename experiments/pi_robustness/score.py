"""Fit and evaluate all four references on the Pi from its saved feature maps."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.pi_robustness.head import AUGMENT, RECIPES, fit
from experiments.transfer_fp32.pack import CATEGORIES


def evaluate(cache, category, out):
    meta = json.loads((cache / f"{category}.json").read_text())
    array = np.load(cache / f"{category}.npy", mmap_mode="r", allow_pickle=False)
    lookup = dict(zip(meta["ids"], array, strict=True))
    if len(lookup) != len(array) or array.shape[1:] != (256, 384) or meta["category"] != category:
        raise ValueError("Mismatched feature cache")
    inputs = [k for k in lookup if k.split("/")[0] not in ("train", *AUGMENT)]
    heads, refs = [], out / "references"
    refs.mkdir(exist_ok=True, parents=True)
    for seed, split in meta["splits"].items():
        for recipe in RECIPES:
            ref = fit(lookup, split, category, recipe, int(seed), meta["model_sha256"])
            ref.save(refs / f"{category}-{seed}-{recipe}.npz")
            heads.append(ref)
    shape = (len(inputs), len(heads))
    scores = np.empty(shape, dtype=np.float64)
    maps = np.empty((*shape, 16, 16), dtype=np.float32)
    # Keep the image order identical across heads. The cache is not used at deployment.
    for i, key in enumerate(inputs):
        for j, head in enumerate(heads):
            scores[i, j], maps[i, j] = head.predict(lookup[key])
        if i % 100 == 0:
            print(category, i, len(inputs), flush=True)
    meta["heads"] = [
        dict(
            recipe=r.recipe,
            seed=r.seed,
            threshold=r.threshold,
            feature_bytes=r.mean.nbytes + r.basis.nbytes,
        )
        for r in heads
    ]
    del meta["ids"], meta["extract_ms"]
    np.savez_compressed(out / f"{category}.npz", images=inputs, scores=scores, maps=maps)
    (out / f"{category}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(category, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--categories", choices=CATEGORIES, nargs="+", default=CATEGORIES)
    args = p.parse_args()
    for category in args.categories:
        evaluate(args.cache, category, args.out)
