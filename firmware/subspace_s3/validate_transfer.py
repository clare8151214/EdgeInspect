"""Evaluate fixed and target-specific SubspaceAD heads on MVTec AD or LOCO AD."""

import argparse
import csv
import json
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from edgead.benchmark import _fixed_grid
from edgead.data import IMAGE_SUFFIXES, fewshot_split, load_image, load_mask
from edgead.metrics import PixelAUROC, image_auroc
from edgead.models import _fit_pca
from firmware.subspace_s3.attention_eval import attention, load_model
from firmware.subspace_s3.export import residual, tensor


@dataclass
class Head:
    mean: np.ndarray
    basis: np.ndarray
    threshold: float


def samples(root):
    """AD uses one mask per defect image. LOCO may have multiple instance masks."""
    result = []
    for path in sorted((root / "test").glob("*/*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        masks = []
        if path.parent.name != "good":
            gt = root / "ground_truth" / path.parent.name
            single = gt / (path.stem + "_mask.png")
            masks = [single] if single.exists() else sorted((gt / path.stem).glob("*.png"))
            if not masks:
                raise ValueError(f"Missing ground truth for {path}")
        result.append((path, masks))
    if {bool(masks) for _, masks in result} != {False, True}:
        raise ValueError(f"Need normal and defective samples in {root / 'test'}")
    return result


def prepare(im, condition):
    if condition == "clean":
        return tensor(im)
    # Apply sensor-space perturbations to the 224 px RGB input in memory.
    rgb = np.asarray(im.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32)
    if condition == "blur":
        rgb = gaussian_filter(rgb, sigma=(1.2, 1.2, 0))
    elif condition in ("dark", "bright"):
        rgb *= {"dark": 0.8, "bright": 1.2}[condition]
    else:
        raise ValueError(condition)
    return tensor(Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8)))


def fit_head(det, compact, split):
    # Both attention paths use the identical head fitted with FP32 attention.
    fit = np.concatenate([compact(tensor(load_image(p))).numpy() for p in split.fit])
    mean, basis = _fit_pca(fit, rank=64)
    if basis.shape[1] != 64:
        raise ValueError("Not enough independent patches for rank 64")
    calibration = []
    for path in split.calibration:
        im = load_image(path)
        m = residual(compact(tensor(im)).numpy(), mean, basis)
        calibration.append(det._postprocess(m, im.size)[0])
    return Head(mean, basis, float(np.quantile(calibration, 0.95, method="higher")))


def metrics(labels, scores, threshold):
    y = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    pred = scores > threshold
    return dict(
        images=len(y),
        defects=int(y.sum()),
        normals=int((~y).sum()),
        tp=int(pred[y].sum()),
        fn=int((~pred[y]).sum()),
        fp=int(pred[~y].sum()),
        tn=int((~pred[~y]).sum()),
        image_auroc=image_auroc(y, scores),
        threshold=threshold,
    )


def evaluate(det, compact, cases, variants, out, condition):
    """Share a feature pass per attention mode across all seed-specific PCA heads."""
    records = []
    with ExitStack() as stack:
        pixels = {k: stack.enter_context(PixelAUROC(out)) for k in variants}
        for path, masks in cases:
            im = load_image(path)
            mask = None
            if masks:
                mask = np.logical_or.reduce([load_mask(p, im.size) for p in masks])
                if not mask.any():
                    raise ValueError(f"Empty ground truth for {path}")
            data = prepare(im, condition)
            features = {}
            row = {"image": f"{path.parent.name}/{path.name}", "label": int(bool(masks))}
            for key, (mode, head) in variants.items():
                if mode not in features:
                    features[mode] = compact(data, partial(attention, mode=mode)).numpy()
                m = residual(features[mode], head.mean, head.basis)
                score, heat = det._postprocess(m, im.size)
                pixels[key].add(*_fixed_grid(heat, mask, 128))
                row[key] = score
            records.append(row)
        labels = [row["label"] for row in records]
        results = {}
        for key, (mode, head) in variants.items():
            scores = np.asarray([r[key] for r in records])
            item = metrics(labels, scores, head.threshold)
            item["pixel_auroc_128"] = pixels[key].compute()
            if mode == "qk" and key.endswith("_qk"):
                ref_key = key.removesuffix("_qk") + "_fp32"
                if ref_key in variants:
                    reference = np.asarray([r[ref_key] for r in records])
                    item["decision_changes"] = int(
                        np.sum((scores > head.threshold) != (reference > head.threshold))
                    )
            results[key] = item
    write_csv(out / (condition + ".csv"), records)
    return results


def write_csv(path, records):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def normal_only(paths, det, compact, heads, out):
    rows = []
    for path in paths:
        im = load_image(path)
        features = compact(tensor(im), partial(attention, mode="qk")).numpy()
        row = {"image": path.name}
        for key, head in heads.items():
            m = residual(features, head.mean, head.basis)
            row[key] = det._postprocess(m, im.size)[0]
        rows.append(row)
    if not rows:
        raise ValueError("Expected additional normal images")
    write_csv(out, rows)
    return {
        key: metrics([0] * len(rows), [r[key] for r in rows], head.threshold)
        for key, head in heads.items()
    }


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    det, compact, mean, basis, threshold = load_model(args.model)
    original = Head(mean, basis, threshold)
    src = json.loads((args.model / "desktop.json").read_text())
    if threshold != src["w4"]["threshold"]:
        raise ValueError("PCA threshold and reference manifest disagree")
    for category in args.category:
        if not category or category in (".", "..") or Path(category).name != category:
            raise ValueError("Invalid category")
        root = args.data / category
        out = args.out / category
        out.mkdir(parents=True, exist_ok=True)
        cases = samples(root)
        variants = {"original_qk": ("qk", original)}
        report = {"category": category, "shots": 4, "splits": {}}
        for seed in args.seeds:
            split = fewshot_split(args.data, category, 4, seed)
            head = fit_head(det, compact, split)
            for mode in ("fp32", "qk"):
                variants[f"target_{seed}_{mode}"] = (mode, head)
            report["splits"][seed] = {
                "fit": [p.name for p in split.fit],
                "calibration": [p.name for p in split.calibration],
            }
        print(category, "testing", len(cases), flush=True)
        report["clean"] = evaluate(det, compact, cases, variants, out, "clean")
        print(category, report["clean"]["original_qk"], flush=True)
        validation = root / "validation/good"
        if validation.is_dir():
            paths = sorted(p for p in validation.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            heads = {k: h for k, (mode, h) in variants.items() if mode == "qk"}
            report["validation"] = normal_only(
                paths, det, compact, heads, out / "validation.csv"
            )
        if args.source_checks:
            if [str(p.relative_to(args.data)) for p, _ in cases] != src["test"]:
                raise ValueError("Use --source-checks only on the source dataset")
            excluded = set(src["fit"] + src["calibration"])
            good = sorted(
                p for p in (root / "train/good").iterdir()
                if p.suffix.lower() in IMAGE_SUFFIXES
                and str(p.relative_to(args.data)) not in excluded
            )
            report["unused_source_normals"] = normal_only(
                good, det, compact, {"original_qk": original}, out / "unused_normals.csv"
            )
            for condition in ("dark", "bright", "blur"):
                report[condition] = evaluate(
                    det, compact, cases, {"original_qk": ("qk", original)}, out, condition
                )
                print(condition, report[condition], flush=True)
        (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print("complete", category, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--category", required=True, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--source-checks", action="store_true")
    main(parser.parse_args())
