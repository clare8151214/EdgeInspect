"""Build one Pi reference from a product's train/good folder. No test set required."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from edgead.data import fewshot_split, load_image
from experiments.pi_robustness.features import change, model_hash
from experiments.pi_robustness.head import AUGMENT, RECIPES, calibrate_stress, fit
from experiments.transfer_fp32.run_small import make_model


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(f"Choose a new reference path: {args.out}")
    if args.out.suffix != ".npz":
        raise ValueError("Expected a .npz reference path")
    split = fewshot_split(args.data, args.category, 4, args.seed)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = make_model("cpu")
    lookup = {}
    names = {"fit": [], "calibration": []}
    for group in names:
        for path in getattr(split, group):
            key = "train/good/" + path.name
            names[group].append(key)
            image = load_image(path).resize((224, 224), Image.Resampling.BICUBIC)
            lookup[key] = model.extract(image).values
            if (group == "fit" and RECIPES[args.recipe][0]) or (
                group == "calibration" and args.stress_calibration
            ):
                for mode in AUGMENT:
                    changed = Image.fromarray(change(np.asarray(image), mode))
                    lookup[mode + "/" + key] = model.extract(changed).values
    ref = fit(lookup, names, args.category, args.recipe, args.seed, model_hash())
    if args.stress_calibration:
        ref = calibrate_stress(ref, lookup, names["calibration"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ref.save(args.out)
    print(
        json.dumps(
            dict(
                category=ref.category,
                recipe=ref.recipe,
                seed=ref.seed,
                split=names,
                threshold=ref.threshold,
                stress_calibration=ref.stress_calibration,
                reference=str(args.out),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--recipe", choices=RECIPES, required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--stress-calibration", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
