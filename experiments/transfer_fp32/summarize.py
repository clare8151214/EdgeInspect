"""Check paired inputs and scores, then evaluate Small and Giant on a shared grid."""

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
from edgead.models import Detector
from experiments.transfer_fp32.pack import CATEGORIES
from firmware.subspace_s3.validate_transfer import metrics, samples

CONDITIONS = {"test": "clean", "train": "unused_normals", "validation": "validation"}


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_predictions(base, category):
    meta = json.loads((base / f"{category}.json").read_text())
    with np.load(base / f"{category}.npz", allow_pickle=False) as z:
        data = dict(
            zip(
                zip(z["images"].tolist(), z["variants"].tolist()),
                zip(z["scores"].tolist(), z["maps"]),
                strict=True,
            )
        )
        if len(data) != len(z["images"]) or meta["category"] != category:
            raise ValueError(f"Duplicate or inconsistent records in {base}/{category}")
    return meta, data


def check_paired(meta, raw):
    for key in ("inputs_sha256", "model_sha256", "splits", "source_seed", "dtype"):
        if meta["gpu"][key] != meta["pi"][key]:
            raise ValueError(f"Unmatched {key}")
    if raw["gpu"].keys() != raw["pi"].keys():
        raise ValueError("Unmatched GPU/Pi image and head pairs")


def make_scorer(meta):
    if "resolution" not in meta:
        return Detector("subspace", "demo", 224)._postprocess

    # Giant uses the upstream OpenCV postprocessing and top 1% aggregation.
    from src.subspacead.post_process.scoring import aggregate_image_score, post_process_map

    def score(raw, size):
        heat = post_process_map(raw, meta["resolution"])
        full = Image.fromarray(heat).resize(size, Image.Resampling.BILINEAR)
        return aggregate_image_score(heat, "mtop1p"), np.asarray(full)

    return score


def evaluate(args, category, devices):
    base = (args.loco if category == "juice_bottle" else args.ad) / category
    masks = {p.relative_to(base).as_posix(): paths for p, paths in samples(base)}
    meta, raw, scorers = {}, {}, {}
    for device in devices:
        meta[device], raw[device] = read_predictions(args.work / device, category)
        scorers[device] = make_scorer(meta[device])
        for head in meta[device]["thresholds"]:
            if {
                key for key, v in raw[device] if v == head and key.startswith("test/")
            } != masks.keys():
                raise ValueError(f"Incomplete test set: {device}/{category}/{head}")
    if "pi" in devices and "gpu" in devices:
        check_paired(meta, raw)
    if any(m["splits"] != meta[devices[0]]["splits"] for m in meta.values()):
        raise ValueError(f"Different calibration or fit images for {category}")
    grouped = defaultdict(list)
    by_image = defaultdict(list)
    for dev, data in raw.items():
        for key, variant in data:
            by_image[key].append((dev, variant))
    with ExitStack() as stack:
        pixels = {}
        for key, configs in sorted(by_image.items()):
            prefix, rel = key.split("/", 1)
            condition = CONDITIONS.get(prefix, prefix)
            filename = key if prefix in CONDITIONS else rel
            label = int(Path(filename).parent.name != "good")
            test = filename.startswith("test/")
            if test:
                with Image.open(base / filename) as image:
                    size = image.size
                paths = masks[filename]
                mask = np.logical_or.reduce([load_mask(p, size) for p in paths]) if paths else None
                if label and (mask is None or not mask.any()):
                    raise ValueError(f"Empty mask for {filename}")
            for dev, variant in configs:
                group = dev, condition, variant
                score, residual = raw[dev][key, variant]
                threshold = meta[dev]["thresholds"][variant]
                if test:
                    recovered, heat = scorers[dev](residual, size)
                    if not np.isclose(score, recovered, rtol=2e-6, atol=1e-6):
                        raise ValueError(f"Score mismatch for {dev}/{key}")
                    if group not in pixels:
                        pixels[group] = stack.enter_context(PixelAUROC(args.work))
                    pixels[group].add(*_fixed_grid(heat, mask, 128))
                grouped[group].append(
                    dict(
                        device=dev,
                        category=category,
                        condition=condition,
                        head=variant,
                        image=filename,
                        label=label,
                        score=score,
                        threshold=threshold,
                        decision=int(score > threshold),
                    )
                )
        summary, rows, pairs = [], [], []
        for group, records in sorted(grouped.items()):
            dev, condition, variant = group
            scores = np.asarray([r["score"] for r in records])
            counts = metrics([r["label"] for r in records], scores, records[0]["threshold"])
            auc = pixels[group].compute() if group in pixels else None
            breakdown = {}
            for defect in ("structural_anomalies", "logical_anomalies"):
                subset = [r for r in records if Path(r["image"]).parent.name == defect]
                breakdown[defect + "_tp"] = sum(r["decision"] for r in subset) if subset else None
            summary.append(
                dict(
                    device=dev,
                    category=category,
                    condition=condition,
                    head=variant,
                    **counts,
                    pixel_auroc_128=auc,
                    **breakdown,
                )
            )
            rows.extend(records)
            if dev == "gpu" and "pi" in devices:
                other = grouped["pi", condition, variant]
                if [r["image"] for r in records] != [r["image"] for r in other]:
                    raise ValueError("Mismatched paired order")
                delta = np.abs(scores - [r["score"] for r in other])
                changes = sum(a["decision"] != b["decision"] for a, b in zip(records, other))
                pairs.append(
                    dict(
                        category=category,
                        condition=condition,
                        head=variant,
                        images=len(records),
                        decision_changes=changes,
                        max_score_delta=delta.max(),
                        mean_score_delta=delta.mean(),
                        threshold_delta=abs(records[0]["threshold"] - other[0]["threshold"]),
                    )
                )
    return summary, rows, pairs, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ad", "loco", "work", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--giant", type=int, choices=(336, 672), nargs="*", default=[])
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    metrics_rows, predictions, pairs, provenance = [], [], [], {}
    for category in CATEGORIES:
        devices = ["gpu", "pi"]
        if category in ("bottle", "juice_bottle"):
            devices.extend("giant" + str(res) for res in args.giant)
        print(category, devices, flush=True)
        summary, rows, comparisons, meta = evaluate(args, category, devices)
        metrics_rows.extend(summary)
        predictions.extend(rows)
        pairs.extend(comparisons)
        provenance[category] = meta
    save(args.out / "metrics.csv", metrics_rows)
    save(args.out / "predictions.csv", predictions)
    save(args.out / "paired.csv", pairs)
    (args.out / "metadata.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
