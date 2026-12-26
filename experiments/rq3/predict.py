"""Use an E7 profile with one or more raw images on the Pi."""

import argparse
import json
from pathlib import Path

import torch

from edgead.data import load_image
from experiments.pi_robustness.features import model_hash
from experiments.pi_robustness.head import POST
from experiments.rq3.cache import prepare
from experiments.rq3.calibration import RULES, raw_cutoff, sample_size, scale, triage
from experiments.rq3.score import load_profile
from experiments.rq3.shots import load_calibrated
from experiments.transfer_fp32.run_small import make_model


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.rule:
        bank, cuts, active = load_calibrated(args.reference, args.category, model_hash())
        rule = args.rule
        if rule not in cuts:
            raise ValueError("This profile has only 8 calibration normals")
        limit = float(cuts[rule])
    else:
        bank, thresholds, active = load_profile(args.reference, args.category, model_hash())
        rule = f"legacy{args.calibration}"
        limit = float(thresholds[(8, 64).index(args.calibration)])
    model = make_model("cpu")
    for path in args.image:
        image = load_image(path)
        result = dict(
            image=str(path),
            category=args.category,
            vectors=len(bank.vectors),
            active=int(active.sum()),
            calibration=sample_size(rule),
            rule=rule,
            threshold=None if rule.startswith("adaptive") else limit,
        )
        try:
            tile, _ = prepare(image, args.category)
        except ValueError as exc:
            print(json.dumps(dict(result, review=True, reason=str(exc), anomaly=None)), flush=True)
            continue
        grid = model.extract(tile).values
        residual = bank.distance(grid, args.category == "screw") * active
        score = POST._postprocess(residual, (224, 224))[0]
        sigma = scale(residual, active) if rule.startswith("adaptive") else 1.0
        threshold = float(raw_cutoff(rule, limit, sigma))
        result.update(
            score=score, threshold=threshold, anomaly=bool(score > threshold), review=False
        )
        if args.review_disagreement:
            legacy = float(cuts[f"legacy{sample_size(rule)}"])
            alarm, review = triage(score, threshold, legacy)
            result.update(
                legacy_threshold=legacy,
                anomaly=None if review else bool(alarm),
                review=bool(review),
            )
            if review:
                result["reason"] = "threshold disagreement"
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--category", choices=("screw", "capsule"), required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--calibration", type=int, choices=(8, 64), default=8, help="Original E7 profiles"
    )
    mode.add_argument("--rule", choices=RULES, help="Shot sweep profiles only")
    p.add_argument("--image", type=Path, nargs="+", required=True)
    p.add_argument(
        "--review-disagreement",
        action="store_true",
        help="Defer when adaptive and legacy rules disagree",
    )
    args = p.parse_args()
    if args.review_disagreement and args.rule not in ("adaptive8", "adaptive64"):
        p.error("--review-disagreement requires --rule adaptive8 or adaptive64")
    run(args)
