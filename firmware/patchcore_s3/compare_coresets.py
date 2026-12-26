"""Evaluate exported PatchCore simulations against Pi decisions for the same held-out images."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from edgead.benchmark import _fixed_grid
from edgead.data import load_mask, test_samples
from edgead.metrics import PixelAUROC, image_auroc
from firmware.patchcore_s3.summarize import postprocess


def compare(data, pi, model):
    config = json.loads((model / "protocol.json").read_text())
    seed = config["seed"]
    run = json.loads((pi / f"seed-{seed}.json").read_text())
    if (config["shots"], config["fit"], config["calibration"]) != (
        run["shots"],
        run["fit"],
        run["calibration"],
    ):
        raise ValueError(
            "Pi and simulated detector must use the same fit and calibration images"
        )
    with (pi / f"seed-{seed}-images.csv").open(newline="") as stream:
        ref = {
            r["image"]: r
            for r in csv.DictReader(stream)
            if r["variant"] == "bank-10pct"
        }
    samples = test_samples(data, "bottle")
    ids = [s.image.relative_to(data).as_posix() for s in samples]
    maps = np.load(model / "simulated-maps.npy")
    if (
        ids != config["test"]
        or set(ids) != set(ref)
        or maps.shape != (len(ids), 28, 28)
    ):
        raise ValueError("Evaluation images must match by name and order")
    labels = np.array([s.label for s in samples], dtype=bool)
    pi_decisions = np.array([int(ref[i]["decision"]) for i in ids], dtype=bool)
    scores = maps.max(axis=(1, 2))
    decisions = scores > config["threshold"]
    with PixelAUROC() as pixels:
        for sample, raw in zip(samples, maps):
            with Image.open(sample.image) as im:
                mask = load_mask(sample.mask, im.size) if sample.mask else None
                pixels.add(*_fixed_grid(postprocess(raw, im.size), mask, 128))
        pixel_auc = pixels.compute()
    refrow = next(r for r in run["rows"] if r["variant"] == "bank-10pct")
    return {
        "seed": seed,
        "backbone_bits": config.get("backbone_bits", 8),
        "coreset_source": config.get("coreset_source", "int8"),
        "test_images": len(ids),
        "threshold": config["threshold"],
        "tp": int(decisions[labels].sum()),
        "fp": int(decisions[~labels].sum()),
        "pi_tp": int(pi_decisions[labels].sum()),
        "pi_fp": int(pi_decisions[~labels].sum()),
        "decisions_matching_pi": int(np.count_nonzero(decisions == pi_decisions)),
        "image_auroc": image_auroc(labels, scores),
        "pi_image_auroc": refrow["image_auroc"],
        "pixel_auroc_128": pixel_auc,
        "pi_pixel_auroc_128": refrow["pixel_auroc_128"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "pi", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", required=True)
    args = parser.parse_args()
    rows = [compare(args.data, args.pi, model) for model in args.model]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
