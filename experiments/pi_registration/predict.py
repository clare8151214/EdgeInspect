"""Single-file or batch inference using the measured Pi registration profiles."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from edgead.data import load_image
from experiments.pi_registration.align import align_bottle
from experiments.pi_registration.juice import JuiceReference, describe
from experiments.pi_registration.screw import local_distance, panels
from experiments.pi_robustness.features import model_hash
from experiments.pi_robustness.head import POST, Reference
from experiments.transfer_fp32.run_small import make_model


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    seed, mode = args.seed, args.mode
    category = mode.split("-")[0]
    root = args.profiles / category
    if mode != "juice":
        model = make_model("cpu")
        prefix = {"bottle": "bottle", "screw": "folded", "juice": "juice_bottle"}[category]
        suffix = "-baseline" if category == "juice" else ""
        reference = Reference.load(
            root / f"{prefix}-{seed}{suffix}.npz",
            "juice_bottle" if category == "juice" else category,
            model_hash(),
        )
        if reference.seed != seed:
            raise ValueError("Seed mismatch")
    if mode == "screw-local":
        bank = np.load(root / f"folded-{seed}-bank.npy", allow_pickle=False)
        local_cut = json.loads((root / "local.json").read_text())[str(seed)]
    if category == "juice":
        suffix = "-cal64" if args.juice_calibration == 64 else ""
        rules = JuiceReference.load(root / f"logic-{args.juice_shots}-{seed}{suffix}.npz")
    for path in args.image:
        image = load_image(path)
        result = dict(image=path.as_posix(), mode=mode, seed=seed, review=False)
        if category == "bottle":
            aligned = align_bottle(np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC)))
            result.update(dx=aligned.dx, dy=aligned.dy)
            if aligned.review:
                print(json.dumps(dict(result, review=True, anomaly=None)), flush=True)
                continue
            values = model.extract(Image.fromarray(aligned.image)).values
            score = reference.predict(values)[0]
            cutoff = reference.threshold
        elif category == "screw":
            try:
                folded, _ = panels(image)
            except ValueError:
                print(json.dumps(dict(result, review=True, anomaly=None)), flush=True)
                continue
            values = model.extract(folded).values
            if mode == "screw-local":
                score = POST._postprocess(local_distance(values, bank, True), (224, 224))[0]
                cutoff = local_cut
            else:
                score = reference.predict(values)[0]
                cutoff = reference.threshold
        else:
            rgb = np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC))
            raw, parts = rules.predict(describe(rgb))
            result.update(
                logic_shots=args.juice_shots,
                calibration=args.juice_calibration,
                parts=parts,
                logic_ratio=raw / rules.threshold,
            )
            score, cutoff = raw / rules.threshold, 1.0
            if mode == "juice-combined":
                values = model.extract(image).values
                result["pca_ratio"] = reference.predict(values)[0] / reference.threshold
                score = max(score, result["pca_ratio"])
        if not np.isfinite([score, cutoff]).all():
            raise ValueError("Invalid prediction")
        print(
            json.dumps(dict(result, score=score, threshold=cutoff, anomaly=score > cutoff)),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument(
        "--mode",
        choices=["bottle", "screw-pca", "screw-local", "juice", "juice-combined"],
        required=True,
    )
    p.add_argument("--seed", choices=[11, 22, 33], type=int, default=11)
    p.add_argument("--juice-shots", type=int, choices=[4, 16], default=4)
    p.add_argument("--juice-calibration", type=int, choices=[8, 64], default=8)
    p.add_argument("--image", type=Path, nargs="+", required=True)
    run(p.parse_args())
