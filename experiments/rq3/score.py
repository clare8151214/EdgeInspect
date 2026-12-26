"""Measure five banks on the same Pi features. No test masks or labels are read."""

import argparse
from pathlib import Path
import json
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from edgead.data import load_image
from experiments.pi_robustness.head import POST
from experiments.rq3.cache import prepare
from experiments.rq3.bank import CONFIGS, Bank, allocate, foreground, reachable


def calibrate(values):
    if len(values) != 64 or not np.isfinite(values).all():
        raise ValueError("Expected 64 valid training normal scores")
    return np.array([np.quantile(values[:n], 0.95, method="higher") for n in (8, 64)])


def load_profile(path, category, model_sha256):
    with np.load(path, allow_pickle=False) as f:
        if "rules" in f:
            raise ValueError("Use --rule with a shot sweep profile")
        if str(f["category"]) != category or str(f["model_sha256"]) != model_sha256:
            raise ValueError("Reference belongs to a different product or backbone")
        ref = Bank(f["vectors"], f["counts"])
        cuts = f["thresholds"]
        if cuts.shape != (2,) or not np.isfinite(cuts).all() or ref.vectors.shape[1] != 384:
            raise ValueError("Invalid profile")
        active = f["active"] if "active" in f else np.ones((16, 16), bool)
        if not ref.counts[reachable(active, category == "screw")].all():
            raise ValueError("Missing reachable reference positions")
        return ref, cuts, active


def measure(cache, category, out, foreground_data=None):
    meta = json.loads((cache / f"{category}.json").read_text())
    features = np.load(cache / f"{category}.npy", mmap_mode="r", allow_pickle=False)
    lookup = dict(zip(meta["ids"], features, strict=True))
    if (
        len(lookup) != len(features)
        or features.shape[1:] != (256, 384)
        or category != meta["category"]
    ):
        raise ValueError("Feature cache mismatch")
    ids = sorted(k for k in lookup if k.startswith("test/"))
    if not ids:
        raise ValueError("Empty test set")
    folded = category == "screw"
    dest = out / category
    dest.mkdir(parents=True, exist_ok=True)
    for seed, split in meta["splits"].items():
        fit, cal = split["fit"], split["calibration"]
        if (
            len(fit) != 4
            or len(cal) != 64
            or len(set(fit + cal)) != 68
            or not all(k.startswith("train/good/") for k in fit + cal)
        ):
            raise ValueError("Expected disjoint training normals")
        normals = np.stack([lookup[k] for k in fit])
        active = np.ones((16, 16), bool)
        if foreground_data is not None:
            tiles = []
            for key in fit:
                src = foreground_data / category / key
                if sha256(src.read_bytes()).hexdigest() != meta["sha256"][key]:
                    raise ValueError(f"Fitting image changed: {key}")
                tiles.append(prepare(load_image(src), category)[0])
            active = foreground(tiles)
        banks = []
        thresholds = []
        for policy, per_cell in CONFIGS:
            bank = allocate(normals, policy, per_cell)
            cuts = calibrate(
                [
                    POST._postprocess(bank.distance(lookup[k], folded) * active, (224, 224))[0]
                    for k in cal
                ]
            )
            path = dest / f"{seed}-{policy}-{per_cell}.npz"
            np.savez(
                path,
                vectors=bank.vectors,
                counts=bank.counts,
                thresholds=cuts,
                category=category,
                **({"active": active} if foreground_data is not None else {}),
                model_sha256=meta["model_sha256"],
            )
            ref, loaded, saved_mask = load_profile(path, category, meta["model_sha256"])
            if not np.array_equal(loaded, cuts) or not np.array_equal(saved_mask, active):
                raise ValueError("Thresholds changed on reload")
            banks.append(ref)
            thresholds.append(loaded)
        shape = (len(banks), len(ids))
        scores = np.empty(shape)
        elapsed = np.empty(shape)
        maps = np.empty((*shape, 16, 16), dtype=np.float32)
        for i, key in enumerate(ids):
            # Cycle the order, so a policy does not always pay the first cache read.
            query = lookup[key]
            for j in range(len(banks)):
                pos = (i + j) % len(banks)
                t = perf_counter_ns()
                m = banks[pos].distance(query, folded)
                if foreground_data is not None:
                    m *= active
                score = POST._postprocess(m, (224, 224))[0]
                elapsed[pos, i] = (perf_counter_ns() - t) / 1e6
                scores[pos, i] = score
                maps[pos, i] = m
        if not np.isfinite(scores).all():
            raise ValueError("Invalid scores")
        np.savez(
            dest / f"run-{seed}.npz",
            ids=ids,
            scores=scores,
            thresholds=thresholds,
            maps=maps,
            ms=elapsed,
            counts=np.stack([b.counts for b in banks]),
            configs=json.dumps(CONFIGS),
            **({"active": active} if foreground_data is not None else {}),
        )
        print(category, seed, len(ids), np.median(elapsed, axis=1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--categories", choices=("screw", "capsule"), nargs="+", default=["screw", "capsule"]
    )
    p.add_argument("--foreground-data", type=Path, help="MVTec root for training-only product mask")
    a = p.parse_args()
    for category in a.categories:
        measure(a.cache, category, a.out, a.foreground_data)
