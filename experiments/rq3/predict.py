"""Use an E7 profile with one or more raw images on the Pi."""

import argparse
import json
from pathlib import Path

import torch

from edgead.data import load_image
from experiments.pi_robustness.features import model_hash
from experiments.pi_robustness.head import POST
from experiments.rq3.cache import prepare
from experiments.rq3.score import load_profile
from experiments.transfer_fp32.run_small import make_model


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    bank, thresholds, active = load_profile(args.reference, args.category, model_hash())
    threshold = float(thresholds[(8, 64).index(args.calibration)])
    model = make_model("cpu")
    for path in args.image:
        image = load_image(path)
        result = dict(
            image=str(path),
            category=args.category,
            vectors=len(bank.vectors),
            active=int(active.sum()),
            calibration=args.calibration,
            threshold=threshold,
        )
        try:
            tile, _ = prepare(image, args.category)
        except ValueError as exc:
            print(json.dumps(dict(result, review=True, reason=str(exc), anomaly=None)), flush=True)
            continue
        grid = model.extract(tile).values
        residual = bank.distance(grid, args.category == "screw") * active
        score = POST._postprocess(residual, (224, 224))[0]
        print(
            json.dumps(dict(result, score=score, anomaly=score > threshold, review=False)),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--category", choices=("screw", "capsule"), required=True)
    p.add_argument("--calibration", type=int, choices=(8, 64), default=8)
    p.add_argument("--image", type=Path, nargs="+", required=True)
    run(p.parse_args())
