"""Run a saved product reference on one or more files on the Raspberry Pi."""

import argparse
import json
from pathlib import Path

import torch

from edgead.data import load_image
from experiments.pi_robustness.features import model_hash
from experiments.pi_robustness.head import Reference
from experiments.transfer_fp32.run_small import make_model


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    fingerprint = model_hash()
    refs = [Reference.load(path, args.category, fingerprint) for path in args.reference]
    detector = make_model("cpu")
    for path in args.image:
        values = detector.extract(load_image(path)).values
        for ref in refs:
            score, _ = ref.predict(values)
            row = dict(
                image=path.as_posix(),
                category=ref.category,
                recipe=ref.recipe,
                seed=ref.seed,
                score=score,
                threshold=ref.threshold,
                stress_calibration=ref.stress_calibration,
                anomaly=score > ref.threshold,
            )
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--category", required=True)
    p.add_argument("--reference", type=Path, nargs="+", required=True)
    p.add_argument("--image", type=Path, nargs="+", required=True)
    run(p.parse_args())
