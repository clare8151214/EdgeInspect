"""Validate Pi scores, evaluate localization and summarize matched product splits."""

import argparse
import csv
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

from edgead.benchmark import _fixed_grid
from edgead.data import load_mask
from edgead.metrics import PixelAUROC
from experiments.pi_robustness.features import change
from experiments.pi_robustness.head import POST, RECIPES
from experiments.transfer_fp32.pack import CATEGORIES
from firmware.subspace_s3.validate_transfer import metrics, samples


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def target(path, masks, condition):
    with Image.open(path) as im:
        size = im.size
    mask = np.logical_or.reduce([load_mask(p, size) for p in masks]) if masks else None
    if condition == "shift":
        # The shift happened at model resolution. Apply the same offset to labels.
        size = (224, 224)
        if mask is not None:
            resized = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
            mask = change(resized[:, :, None], "shift")[:, :, 0]
    if mask is not None and not mask.any():
        raise ValueError(f"Empty test mask: {path}")
    return size, mask


def evaluate(args, category):
    base = (args.loco if category == "juice_bottle" else args.ad) / category
    truth = {p.relative_to(base).as_posix(): masks for p, masks in samples(base)}
    meta = json.loads((args.scores / f"{category}.json").read_text())
    with np.load(args.scores / f"{category}.npz", allow_pickle=False) as data:
        ids, scores, residuals = data["images"].tolist(), data["scores"], data["maps"]
    groups = defaultdict(dict)
    for i, key in enumerate(ids):
        prefix, rel = key.split("/", 1)
        if prefix in ("test", "validation"):
            prefix = "clean" if prefix == "test" else prefix
            rel = key
        groups[prefix][rel] = i
    heads = meta["heads"]
    index = {(h["seed"], h["recipe"]): j for j, h in enumerate(heads)}
    if (
        len(index) != len(heads)
        or len(set(ids)) != len(ids)
        or scores.shape != (len(ids), len(heads))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid Pi prediction table")
    per_seed, per_image = [], []
    for condition, cases in groups.items():
        validation = condition == "validation"
        if not validation and cases.keys() != truth.keys():
            raise ValueError(f"Incomplete {category}/{condition}")
        if validation and set(cases) != {
            p.relative_to(base).as_posix() for p in (base / "validation/good").glob("*.png")
        }:
            raise ValueError("Incomplete validation set")
        labels = np.array([Path(k).parent.name != "good" for k in cases])
        print(category, condition, len(cases), flush=True)
        with ExitStack() as stack:
            pix = [stack.enter_context(PixelAUROC(args.scores)) for _ in heads]
            for name, i in cases.items():
                if not validation:
                    size, mask = target(base / name, truth[name], condition)
                    for j in range(len(heads)):
                        recovered, heat = POST._postprocess(residuals[i, j], size)
                        if not np.isclose(scores[i, j], recovered, rtol=2e-6, atol=1e-7):
                            raise ValueError(f"Pi score mismatch: {name}")
                        pix[j].add(*_fixed_grid(heat, mask, 128))
                for seed in sorted({h["seed"] for h in heads}):
                    per_image.append(
                        dict(
                            category=category,
                            condition=condition,
                            seed=seed,
                            image=name,
                            label=int(Path(name).parent.name != "good"),
                            **{r: scores[i, index[seed, r]] for r in RECIPES},
                        )
                    )
            for j, head in enumerate(heads):
                values = scores[list(cases.values()), j]
                pred = values > head["threshold"]
                k = index[head["seed"], "baseline"]
                original = scores[list(cases.values()), k] > heads[k]["threshold"]
                counts = metrics(labels, values, head["threshold"])
                subtypes = {}
                for kind in ("structural_anomalies", "logical_anomalies"):
                    use = np.array([Path(p).parent.name == kind for p in cases])
                    subtypes[kind + "_tp"] = int(pred[use].sum()) if use.any() else None
                per_seed.append(
                    dict(
                        category=category,
                        condition=condition,
                        seed=head["seed"],
                        recipe=head["recipe"],
                        **counts,
                        pixel_auroc_128=pix[j].compute() if not validation else None,
                        errors_fixed=int(((original != labels) & (pred == labels)).sum()),
                        new_errors=int(((original == labels) & (pred != labels)).sum()),
                        **subtypes,
                    )
                )
    return per_seed, per_image, meta


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"], row["condition"], row["recipe"]].append(row)
    for (cat, cond, recipe), runs in groups.items():

        def average(key):
            return float(np.mean([r[key] for r in runs])) if runs[0][key] is not None else None

        normal, anomaly = runs[0]["normals"], runs[0]["defects"]
        yield dict(
            category=cat,
            condition=cond,
            recipe=recipe,
            seeds=len(runs),
            normals_per_seed=normal,
            defects_per_seed=anomaly,
            mean_fp=average("fp"),
            mean_fn=average("fn"),
            fpr=average("fp") / normal,
            recall=average("tp") / anomaly if anomaly else None,
            image_auroc=average("image_auroc"),
            pixel_auroc_128=average("pixel_auroc_128"),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ad", "loco", "scores", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--categories", choices=CATEGORIES, nargs="+", default=CATEGORIES)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for category in args.categories:
        rows, images, meta = evaluate(args, category)
        out = args.out / category
        out.mkdir(exist_ok=True)
        save(out / "metrics.csv", rows)
        save(out / "scores.csv", images)
        save(out / "summary.csv", list(aggregate(rows)))
        (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
