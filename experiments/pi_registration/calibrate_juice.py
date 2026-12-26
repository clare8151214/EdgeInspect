"""Exploratory sensitivity check using a larger, normal-only training calibration pool."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from edgead.data import fewshot_split, load_image
from experiments.pi_registration.inspect_juice import read, write
from experiments.pi_registration.juice import describe, JuiceReference


def pack(args):
    prior = json.loads((args.results / "splits.json").read_text())
    groups, images = {}, {}
    for seed, split in prior.items():
        normal = fewshot_split(args.loco, "juice_bottle", 72, int(seed))
        paths = normal.calibration + normal.fit
        ids = [p.relative_to(args.loco / "juice_bottle").as_posix() for p in paths]
        if ids[:8] != split["calibration"] or ids[8:24] != split["fit16"] or len(set(ids)) != 80:
            raise ValueError("Not nested with the earlier 16+8 normals")
        groups[seed] = ids[:8] + ids[24:]
        for key in groups[seed]:
            if key not in images:
                image = load_image(args.loco / "juice_bottle" / key)
                images[key] = np.array(image.resize((224, 224), Image.Resampling.BICUBIC))
    np.savez(
        args.input,
        images=np.stack(list(images.values())),
        ids=list(images),
        groups=json.dumps(groups),
    )


def evaluate(args):
    with np.load(args.input, allow_pickle=False) as z:
        features = {k: describe(rgb) for k, rgb in zip(z["ids"].tolist(), z["images"], strict=True)}
        groups = json.loads(str(z["groups"]))
    rows = read(args.results / "scores.csv")
    splits = json.loads((args.results / "splits.json").read_text())
    summary, calibration = [], []
    for seed, ids in groups.items():
        if (
            len(ids) != 64
            or len(set(ids)) != 64
            or set(ids) & set(splits[seed]["fit16"])
            or not all(k.startswith("train/good/") for k in ids)
        ):
            raise ValueError("Unverified normal calibration set")
        for shot in (4, 16):
            ref = JuiceReference.load(args.results / f"logic-{shot}-{seed}.npz")
            scores = [ref.predict(features[k])[0] for k in ids]
            for k, score in zip(ids, scores):
                calibration.append(dict(seed=seed, logic_shots=shot, image=k, score=score))
            previous = ref.threshold
            ref.threshold = float(np.quantile(scores, 0.95, method="higher"))
            ref.save(args.results / f"logic-{shot}-{seed}-cal64.npz")
            cases = [r for r in rows if r["seed"] == seed and int(r["normal_examples"]) == shot]
            counts = {}
            for subset in ("logical_anomalies", "structural_anomalies", "good", "validation"):
                prefix = "test/" + subset + "/" if subset != "validation" else "validation/"
                selected = [r for r in cases if r["image"].startswith(prefix)]
                # Preserve the stored scores. The inclusive rank comparison is avoided
                # by using the same strict cutoff as the original detector.
                counts[subset] = sum(float(r["logic"]) * previous > ref.threshold for r in selected)
            summary.append(
                dict(
                    seed=seed,
                    logic_shots=shot,
                    previous_threshold=previous,
                    threshold=ref.threshold,
                    logical_tp=counts["logical_anomalies"],
                    structural_tp=counts["structural_anomalies"],
                    fp=counts["good"],
                    validation_fp=counts["validation"],
                )
            )
    write(args.results / "calibration64.csv", summary)
    write(args.results / "calibration64_normals.csv", calibration)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument(
        "--loco", type=Path, help="Pack normal images from this root. Omit to score the pack."
    )
    args = p.parse_args()
    (pack if args.loco else evaluate)(args)
