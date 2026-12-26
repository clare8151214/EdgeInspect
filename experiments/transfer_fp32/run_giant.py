"""Use the E1 checkout's Giant extractor, PCA and scoring with a held-out cutoff."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.transfer_fp32.pack import perturb

# Set E1_WORKDIR and include upstream/e1 in PYTHONPATH (see results/transfer-fp32).
from subspace_runner import MODEL, FeatureExtractor, keep_saliency_attention
from src.subspacead.core.pca import PCAModel
from src.subspacead.data.transforms import get_augmentation_transform
from src.subspacead.post_process.scoring import (
    aggregate_image_score,
    calculate_anomaly_scores,
    post_process_map,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def run(args):
    set_seed(11)
    res = args.res
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    extractor = FeatureExtractor(str(MODEL))
    if res == 672:
        keep_saliency_attention(extractor.model, 6)
    param = next(extractor.model.parameters())
    if not param.is_cuda or param.dtype != torch.float32:
        raise RuntimeError("Expected FP32 CUDA model")
    with (MODEL / "model.safetensors").open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            digest.update(block)
        fingerprint = digest.hexdigest()
    meta = dict(
        model_sha256=fingerprint,
        backend=torch.cuda.get_device_name(),
        torch=torch.__version__,
        device=str(param.device),
        dtype=str(param.dtype),
        resolution=res,
        source_seed=11,
    )
    print(meta, flush=True)
    grid = res // 14
    layers = list(range(-12, -19, -1))

    def encode(im):
        tokens, shape, _ = extractor.extract_tokens(
            [im], res, layers, "mean", [], False, use_clahe=False, dino_saliency_layer=6
        )
        if shape != (grid, grid):
            raise ValueError(shape)
        return tokens.reshape(grid * grid, -1)

    def fit(split, seed):
        set_seed(seed)
        paths = sorted(split["fit"])
        random.shuffle(paths)
        augment = get_augmentation_transform(["rotate"], res)

        # The upstream streaming PCA requests a fresh generator on each pass.
        def generate():
            for key in paths:
                im = read(key)
                yield encode(im)
                for _ in range(30):
                    yield encode(augment(im))

        dim = extractor.model.config.hidden_size
        count = len(paths) * 31
        params = PCAModel(ev=0.99).fit(generate, dim, grid * grid * count, count)
        calibration = [infer(encode(read(k)), params)[0] for k in split["calibration"]]
        return params, float(np.quantile(calibration, 0.95, method="higher"))

    def infer(features, params):
        raw = calculate_anomaly_scores(features, params, "reconstruction", 0).reshape(grid, grid)
        heat = post_process_map(raw, res)
        return aggregate_image_score(heat, "mtop1p"), raw.astype(np.float32)

    for category, root in [("bottle", args.ad), ("juice_bottle", args.loco)]:
        with np.load(args.inputs / f"{category}.npz", allow_pickle=False) as data:
            splits = json.loads(str(data["splits"]))
            checksums = json.loads(str(data["source"]))
            ids = data["ids"].tolist()

        def read(key):
            path = root / category / key
            if hashlib.sha256(path.read_bytes()).hexdigest() != checksums[key]:
                raise ValueError(f"Input changed: {path}")
            with Image.open(path) as im:
                return im.convert("RGB")

        if category == "bottle":
            source = fit(splits["11"], 11)
            heads = {"original": source}
        else:
            heads = {"original": source}
            for seed, split in splits.items():
                heads["target_" + seed] = fit(split, int(seed))
        info = dict(
            **meta,
            category=category,
            splits=splits,
            thresholds={k: v[1] for k, v in heads.items()},
            pca_ranks={k: int(v[0]["k"]) for k, v in heads.items()},
        )
        print(category, info["thresholds"], info["pca_ranks"], flush=True)
        names, variants, scores, maps = [], [], [], []
        tests = [key for key in ids if not key.startswith("train/")]
        for i, key in enumerate(tests):
            if i % 50 == 0:
                print(category, i, len(tests), flush=True)
            prefix, rel = key.split("/", 1)
            if prefix in ("test", "validation"):
                image = read(key)
            else:
                rgb = np.asarray(read(rel).resize((res, res), Image.Resampling.BICUBIC))
                image = Image.fromarray(perturb(rgb, prefix))
            features = encode(image)
            for variant, (params, _) in heads.items():
                score, residual = infer(features, params)
                names.append(key)
                variants.append(variant)
                scores.append(score)
                maps.append(residual)
        np.savez_compressed(
            args.out / f"{category}.npz", images=names, variants=variants, maps=maps, scores=scores
        )
        (args.out / f"{category}.json").write_text(json.dumps(info, indent=2) + "\n")
        print(category, "done", len(tests), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ad", "loco", "inputs", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--res", type=int, choices=(336, 672), default=336)
    run(parser.parse_args())
