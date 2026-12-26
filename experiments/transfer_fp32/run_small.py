"""Run the same six-block SubspaceAD model on one native FP32 device."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import transformers

from edgead.models import Detector


def temperature():
    path = Path("/sys/class/thermal/thermal_zone0/temp")
    return (
        int(path.read_text()) / 1000 if path.exists() and platform.machine() == "aarch64" else None
    )


def make_model(device):
    return Detector("subspace", "dinov2_small_6block", 224, rank=64, device=device)


def infer(model, feature):
    m = model._residuals(feature.values).reshape(16, 16)
    score = model._postprocess(m, (224, 224))[0]
    if not np.isfinite(m).all() or not np.isfinite(score):
        raise ValueError("Invalid residual or score")
    return score, m


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)
    model = make_model(device)
    weights = Path(os.environ["EDGEAD_DINO_MODEL_DIR"]) / "dinov2-with-registers-small-6block"
    param = next(model._backbone.model.parameters())
    if param.device.type != device or param.dtype != torch.float32:
        raise RuntimeError("Unexpected device or dtype")
    meta = dict(
        arch=platform.machine(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        device=str(param.device),
        dtype=str(param.dtype),
        numpy=np.__version__,
        model_sha256=hashlib.sha256((weights / "model.safetensors").read_bytes()).hexdigest(),
        backend=torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
    )
    print(meta, flush=True)
    source = None
    for category in ("bottle", "juice_bottle", "metal_nut", "screw", "capsule"):
        path = args.inputs / f"{category}.npz"
        with np.load(path, allow_pickle=False) as data:
            rgb, ids = data["images"], data["ids"].tolist()
            splits = json.loads(str(data["splits"]))
        lookup = dict(zip(ids, rgb))
        cached = {}

        def extract(key):
            return model._backbone.extract(Image.fromarray(lookup[key]), 224)

        def train_feature(key):
            if key not in cached:
                cached[key] = extract(key)
            return cached[key]

        heads = {}
        for seed, split in splits.items():
            head = make_model(device)
            head.fit_features([train_feature(k) for k in split["fit"]])
            calibration = [infer(head, train_feature(k))[0] for k in split["calibration"]]
            cutoff = float(np.quantile(calibration, 0.95, method="higher"))
            heads["target_" + seed] = (head, cutoff)
        if category == "bottle":
            source = heads["target_11"]
        heads["original"] = source
        used = set(splits["11"]["fit"] + splits["11"]["calibration"])
        tests = [
            k for k in ids if not k.startswith("train/") or (category == "bottle" and k not in used)
        ]
        names, variants, scores, maps = [], [], [], []
        temps = []
        for i, key in enumerate(tests):
            if i % 50 == 0:
                temps.append(temperature())
                print(category, i, len(tests), temps[-1], flush=True)
            feature = cached[key] if key in cached else extract(key)
            for variant, (head, threshold) in heads.items():
                if variant != "original" and not key.startswith(("test/", "validation/")):
                    continue
                score, residual = infer(head, feature)
                names.append(key)
                variants.append(variant)
                scores.append(score)
                maps.append(residual)
        np.savez_compressed(
            args.out / f"{category}.npz", images=names, variants=variants, maps=maps, scores=scores
        )
        info = dict(
            **meta,
            category=category,
            source_seed=11,
            splits=splits,
            inputs_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            thresholds={k: v[1] for k, v in heads.items()},
            sampled_temp_c=temps,
        )
        (args.out / f"{category}.json").write_text(json.dumps(info, indent=2) + "\n")
        print(category, "done", len(tests), info["thresholds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cuda", "cpu"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    run(p.parse_args())
