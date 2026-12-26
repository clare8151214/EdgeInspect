"""Paired Raspberry Pi registration experiment with frozen product references."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from PIL import Image
import torch

from experiments.pi_registration.align import align_bottle
from experiments.pi_robustness.features import change, model_hash
from experiments.pi_robustness.head import Reference
from experiments.transfer_fp32.run_small import make_model, temperature

SEEDS = (11, 22, 33)
OFFSETS = ((-6, 4), (4, -5), (-4, -3), (6, 2), (-2, 6), (0, -6), (5, -4), (-5, 0))


def shifted(image, dx, dy):
    """Synthetic test generator only. Offsets are never passed to the aligner."""
    pad = ((max(0, dy), max(0, -dy)), (max(0, dx), max(0, -dx)))
    if image.ndim == 3:
        pad += ((0, 0),)
    y, x = max(0, -dy), max(0, -dx)
    return np.pad(image, pad, mode="reflect")[y : y + 224, x : x + 224]


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    model = make_model("cpu")
    sha = model_hash()
    refs = [Reference.load(args.refs / f"bottle-{s}.npz", "bottle", sha) for s in SEEDS]
    if not all(
        r.stress_calibration and r.recipe == "augment" and r.seed == s for s, r in zip(SEEDS, refs)
    ):
        raise ValueError("Expected the three calibrated augmented bottle references")
    with np.load(args.input, allow_pickle=False) as data:
        inputs = dict(zip(data["ids"].tolist(), data["images"], strict=True))
    keys = sorted(k for k in inputs if k.startswith("test/"))
    if not keys:
        raise ValueError("Missing bottle tests")
    order = np.random.default_rng(2026).permutation(len(keys))
    model.extract(Image.fromarray(inputs[keys[0]]))
    records, maps, temps = [], [], []
    for i, j in enumerate(order):
        if i % 10 == 0:
            temps.append(temperature())
            print(i, len(keys), temps[-1], flush=True)
        key = keys[j]
        offsets = {"clean": (0, 0), "shift": (5, 3), "varied": OFFSETS[i % len(OFFSETS)]}
        if args.stress:
            offsets = {"bright_shift": (5, 3), "blur_shift": (5, 3)}
        for condition, (dx, dy) in offsets.items():
            source = condition.removesuffix("_shift") + "/" + key if args.stress else key
            image = shifted(inputs[source], dx, dy)
            if condition == "shift" and not np.array_equal(image, change(inputs[key], "shift")):
                raise ValueError("Shift differs from the original Pi test")
            start = perf_counter_ns()
            a = align_bottle(image)
            elapsed = (perf_counter_ns() - start) / 1e6
            frames = [("raw", image), ("registered", a.image)]
            if i % 2:
                frames.reverse()
            for method, rgb in frames:
                start = perf_counter_ns()
                values = model.extract(Image.fromarray(rgb)).values
                backbone = (perf_counter_ns() - start) / 1e6
                for ref in refs:
                    score, residual = ref.predict(values)
                    records.append(
                        dict(
                            image=key,
                            condition=condition,
                            method=method,
                            seed=ref.seed,
                            dx=dx,
                            dy=dy,
                            estimated_dx=a.dx,
                            estimated_dy=a.dy,
                            review=int(a.review),
                            align_ms=elapsed if method == "registered" else 0,
                            extract_ms=backbone,
                            score=score,
                            threshold=ref.threshold,
                            anomaly=int(score > ref.threshold),
                        )
                    )
                    maps.append(residual)
    np.savez_compressed(args.out / "patches.npz", maps=maps)
    with (args.out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    meta = dict(
        arch=platform.machine(),
        torch=torch.__version__,
        model_sha256=sha,
        inputs_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        sampled_temp_c=temps,
        seeds=SEEDS,
        offsets=OFFSETS,
    )
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "refs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--stress", action="store_true", help="Test brightness and blur with a shift")
    args = p.parse_args()
    if args.stress:
        args.out = args.out / "stress"
    run(args)
