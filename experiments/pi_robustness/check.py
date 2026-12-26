"""Check the matched Pi baseline and isolate the effect of bottle calibration."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.pi_robustness.head import Reference
from experiments.pi_robustness.summarize import save
from experiments.transfer_fp32.pack import CATEGORIES
from firmware.subspace_s3.validate_transfer import metrics


def rows(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def matched(category, prior, report):
    root = report / category
    meta = json.loads((root / "metadata.json").read_text())
    old = json.loads((prior / "metadata.json").read_text())[category]["pi"]
    for key in ("model_sha256", "inputs_sha256", "splits"):
        if meta[key] != old[key]:
            raise ValueError(f"Mismatch for {category}: {key}")
    predictions = {
        (r["condition"], r["seed"], r["image"]): float(r["baseline"])
        for r in rows(root / "scores.csv")
    }
    cut = {
        (r["condition"], r["seed"]): float(r["threshold"])
        for r in rows(root / "metrics.csv")
        if r["recipe"] == "baseline"
    }
    deltas = []
    for r in rows(prior / "predictions.csv"):
        if r["device"] != "pi" or r["category"] != category:
            continue
        cond = r["condition"]
        if r["head"].startswith("target_"):
            seed = r["head"].split("_")[1]
        elif category == "bottle" and cond in ("bright", "dark", "blur"):
            seed = "11"
        else:
            continue
        score = predictions[cond, seed, r["image"]]
        threshold = cut[cond, seed]
        deltas.append(
            (
                abs(score - float(r["score"])),
                abs(threshold - float(r["threshold"])),
                int(score > threshold) != int(r["decision"]),
            )
        )
    return dict(
        category=category,
        pairs=len(deltas),
        max_score_delta=max(x[0] for x in deltas),
        max_threshold_delta=max(x[1] for x in deltas),
        decision_changes=sum(x[2] for x in deltas),
    )


def stress_calibration(report, references, calibrated):
    root = report / "bottle"
    sha = json.loads((root / "metadata.json").read_text())["model_sha256"]
    groups = defaultdict(list)
    for row in rows(root / "scores.csv"):
        groups[int(row["seed"]), row["condition"]].append(row)
    for (seed, condition), items in groups.items():
        ref = Reference.load(references / f"bottle-{seed}-augment.npz", "bottle", sha)
        test = Reference.load(calibrated / f"bottle-{seed}.npz", "bottle", sha)
        if (
            not test.stress_calibration
            or test.recipe != "augment"
            or test.seed != seed
            or test.threshold < ref.threshold
            or not np.array_equal(ref.mean, test.mean)
            or not np.array_equal(ref.basis, test.basis)
        ):
            raise ValueError("Calibration comparison requires identical PCA parameters")
        values = np.array([float(r["augment"]) for r in items])
        y = np.array([int(r["label"]) for r in items])
        old = metrics(y, values, ref.threshold)
        new = metrics(y, values, test.threshold)
        yield dict(
            seed=seed,
            condition=condition,
            previous_threshold=ref.threshold,
            previous_fp=old["fp"],
            previous_fn=old["fn"],
            **new,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=Path("results/transfer-fp32"))
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--calibrated", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    args = parser.parse_args()
    save(
        args.report / "baseline_check.csv",
        [matched(c, args.prior, args.report) for c in args.categories],
    )
    save(
        args.report / "bottle/calibration.csv",
        list(stress_calibration(args.report, args.references, args.calibrated)),
    )
