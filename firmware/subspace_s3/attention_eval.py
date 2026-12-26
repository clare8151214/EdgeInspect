"""Compare attention arithmetic with immutable W4 model, PCA and decision threshold."""

import argparse
import csv
import json
import struct
from functools import partial
from pathlib import Path

import numpy as np
import torch

from edgead.benchmark import _fixed_grid
from edgead.data import load_image, load_mask, test_samples
from edgead.metrics import PixelAUROC, image_auroc
from edgead.models import Detector
from firmware.subspace_s3.export import Compact, attention_fp32, residual, tensor


def quantize(x, axis):
    peak = x.abs().amax(dim=axis, keepdim=True).clamp(min=1e-12)
    return torch.floor(x * (127.0 / peak) + 0.5), peak / 127.0


def attention(q, k, v, mode):
    """Use FP32 to emulate bounded INT8 products with exact integer sums."""
    if mode == "fp32":
        return attention_fp32(q, k, v)
    qi, qs = quantize(q, -1)
    ki, ks = quantize(k, -1)
    logits = ((qi @ ki.transpose(1, 2)) * (qs * 0.125)) * ks.transpose(1, 2)
    weights = (logits - logits.amax(dim=-1, keepdim=True)).exp()
    denom = weights.sum(dim=-1, keepdim=True)
    if mode == "qk":
        return (weights @ v) / denom
    if mode not in {"int8", "res"}:
        raise ValueError(f"Unknown attention mode {mode}")
    vi, vs = quantize(v, 1)
    p = torch.floor(weights * 127 + 0.5)
    total = p @ vi
    if mode == "res":
        rem = torch.floor((weights * 127 - p) * 252 + 0.5)
        total += (rem @ vi) / 252.0
    return total * (vs / 127.0) / denom


def load_model(model):
    det = Detector("subspace", "dinov2_small_6block", 224, rank=64)
    compact = Compact(det._backbone.model, [(torch.arange(1536), torch.zeros(384))] * 6)
    front = (model / "w4_front.bin").read_bytes()
    tail = (model / "w4_tail.bin").read_bytes()
    magic, width, length, threshold = struct.unpack_from("<4sIIf", front)
    size = (1 + 64) * 384
    if (
        (magic, width, length) != (b"DS61", 1536, len(tail))
        or front[16 + size * 4 :] != compact.parts[0]
        or tail != compact.parts[1]
    ):
        raise ValueError("Checkpoint parameters differ from the firmware export")
    pca = np.frombuffer(front, dtype="<f4", count=size, offset=16).reshape(65, 384)
    return det, compact, pca[0], pca[1:].T, threshold


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=True)
    det, compact, mean, basis, threshold = load_model(args.model)
    report = json.loads((args.model / "desktop.json").read_text())
    samples = test_samples(args.data, "bottle")
    ids = [str(s.image.relative_to(args.data)) for s in samples]
    if ids != report["test"] or report["w4"]["threshold"] != threshold:
        raise ValueError("Image list or threshold differs from export")
    inputs = []
    for s in samples:
        im = load_image(s.image)
        inputs.append((tensor(im), im.size, load_mask(s.mask, im.size) if s.mask else None))
    labels = np.array([s.label for s in samples], dtype=bool)
    summary = {
        "threshold": threshold,
        "images": len(labels),
        "defects": int(labels.sum()),
        "reference": "W4A8 linear layers with FP32 attention, original PCA and threshold",
    }
    rows = [{"image": name, "label": int(label)} for name, label in zip(ids, labels)]
    for mode in ("fp32", "qk", "int8", "res"):
        scores, maps = [], []
        with PixelAUROC(args.out) as pix:
            for row, (x, size, mask) in zip(rows, inputs):
                features = compact(x, partial(attention, mode=mode)).numpy()
                m = residual(features, mean, basis)
                score, heat = det._postprocess(m, size)
                pix.add(*_fixed_grid(heat, mask, 128))
                maps.append(m)
                row[mode] = score
                scores.append(score)
            pixel_auc = pix.compute()
        scores = np.asarray(scores)
        maps = np.asarray(maps)
        if mode == "fp32":
            ref_scores, ref_maps = scores, maps
        pred = scores > threshold
        summary[mode] = {
            "image_auroc": image_auroc(labels, scores),
            "pixel_auroc_128": pixel_auc,
            "true_positives": int(pred[labels].sum()),
            "false_positives": int(pred[~labels].sum()),
            "decision_changes": int((pred != (ref_scores > threshold)).sum()),
            "max_score_change": float(np.abs(scores - ref_scores).max()),
            "patch_mae": float(np.abs(maps - ref_maps).mean()),
            "max_patch_change": float(np.abs(maps - ref_maps).max()),
        }
        np.savez_compressed(args.out / (mode + ".npz"), maps=maps, scores=scores)
        print(mode, summary[mode], flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())
