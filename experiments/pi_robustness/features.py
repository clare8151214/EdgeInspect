"""Cache native Pi features, sharing each forward pass across scoring methods."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from experiments.pi_robustness.head import AUGMENT
from experiments.transfer_fp32.pack import CATEGORIES
from experiments.transfer_fp32.run_small import make_model, temperature

EXTRA_TEST = ("warm", "shift")


def model_hash():
    weights = Path(os.environ["EDGEAD_DINO_MODEL_DIR"]) / "dinov2-with-registers-small-6block"
    return hashlib.sha256((weights / "model.safetensors").read_bytes()).hexdigest()


def change(rgb, mode):
    # Inputs are already resized. No calibrated/test image enters the fit augmentations.
    if mode == "shift":
        return np.pad(rgb, ((3, 0), (5, 0), (0, 0)), mode="reflect")[:-3, :-5]
    x = rgb.astype(np.float32)
    if mode == "soft_fit":
        x = gaussian_filter(x, sigma=(0.9, 0.9, 0))
    else:
        x *= {"dim_fit": 0.85, "light_fit": 1.15, "warm": [1.12, 1.0, 0.88]}[mode]
    return np.rint(x).clip(0, 255).astype(np.uint8)


def jobs(ids, splits, category):
    fit = {key for split in splits.values() for key in split["fit"]}
    cal = {key for split in splits.values() for key in split["calibration"]}
    if not (fit | cal).issubset(ids):
        raise ValueError("Missing normal references")
    for key in sorted(fit | cal):
        yield key, None
        if key in fit:
            for mode in AUGMENT:
                yield key, mode
    for key in ids:
        if key.startswith("train/"):
            continue
        yield key, None
        if category == "bottle" and key.startswith("test/"):
            for mode in EXTRA_TEST:
                yield key, mode


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    model = make_model("cpu")
    param = next(model._backbone.model.parameters())
    if param.dtype != torch.float32 or param.device.type != "cpu":
        raise RuntimeError("Expected a CPU FP32 model")
    info = dict(
        arch=platform.machine(),
        torch=torch.__version__,
        dtype=str(param.dtype),
        model_sha256=model_hash(),
    )
    print(info, flush=True)
    for category in args.categories:
        source = args.inputs / f"{category}.npz"
        with np.load(source, allow_pickle=False) as data:
            ids = data["ids"].tolist()
            splits = json.loads(str(data["splits"]))
            images = dict(zip(ids, data["images"], strict=True))
        tasks = list(jobs(ids, splits, category))
        names = [key if mode is None else mode + "/" + key for key, mode in tasks]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate input")
        path = args.out / (category + ".npy")
        meta = path.with_suffix(".json")
        if path.exists() or meta.exists():
            raise FileExistsError(f"Use a new output path or omit completed category {category}")
        cache = np.lib.format.open_memmap(
            path, mode="w+", dtype="float32", shape=(len(tasks), 256, 384)
        )
        elapsed, temps = [], []
        for i, (key, mode) in enumerate(tasks):
            if i % 50 == 0:
                temps.append(temperature())
                print(category, i, len(tasks), temps[-1], flush=True)
            image = images[key] if mode is None else change(images[key], mode)
            start = perf_counter()
            values = model.extract(Image.fromarray(image)).values
            elapsed.append((perf_counter() - start) * 1000)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite features at {key}")
            cache[i] = values
        cache.flush()
        del cache
        meta.write_text(
            json.dumps(
                dict(
                    **info,
                    category=category,
                    ids=names,
                    splits=splits,
                    sampled_temp_c=temps,
                    extract_ms=elapsed,
                    inputs_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                )
            )
        )
        print(category, "done", len(names), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--categories", choices=CATEGORIES, nargs="+", default=CATEGORIES)
    run(p.parse_args())
