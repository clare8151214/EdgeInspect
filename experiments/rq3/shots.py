"""Fit and score the paired RQ3 shot sweep on the Pi. No test labels or masks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from edgead.data import DEFAULT_SEEDS, DEFAULT_SHOTS, load_image
from experiments.pi_robustness.head import POST
from experiments.rq3.bank import BUDGETS, TILES, Bank, allocate, allocate_tiles, foreground
from experiments.rq3.cache import prepare, splits
from experiments.rq3.calibration import RULES, limits, sample_size, scale
from experiments.rq3.holdout import unused


def configs(shots):
    for policy, percent in BUDGETS:
        yield "tile", policy, percent
    if shots == 4:
        # Bridge to the original per-cell 512-vector comparison.
        for policy in ("uniform", "adaptive"):
            yield "cell", policy, 50


def name(seed, shots, layout, policy, percent):
    return f"{seed}-{shots}shot-{layout}-{policy}-{percent}"


def load_calibrated(path, category, model_sha256):
    with np.load(path, allow_pickle=False) as z:
        if "rules" not in z:
            raise ValueError("Use --calibration with an original E7 profile")
        shots, layout = int(z["shots"]), str(z["layout"])
        policy, percent = str(z["policy"]), int(z["percent"])
        bank = Bank(z["vectors"], z["counts"])
        active, cuts = z["active"], z["limits"]
        rules = tuple(z["rules"].tolist())
        short = tuple(r for r in RULES if sample_size(r) == 8)
        if (
            str(z["category"]) != category
            or str(z["model_sha256"]) != model_sha256
            or shots not in DEFAULT_SHOTS
            or (layout, policy, percent) not in configs(shots)
            or bank.vectors.shape != (256 * shots * percent // 100, 384)
            or bank.counts.max() > shots
            or not bank.counts[TILES].sum(axis=1).all()
            or (layout == "cell" and not bank.counts.all())
            or (layout == "cell" and policy == "uniform" and not np.all(bank.counts == 2))
            or (
                layout == "tile"
                and policy == "uniform"
                and not np.all(bank.counts[TILES].sum(axis=1) == 4 * shots * percent // 100)
            )
            or active.dtype != np.bool_
            or active.shape != (16, 16)
            or not active.any()
            or rules not in (RULES, short)
            or cuts.shape != (len(rules),)
            or not np.isfinite(cuts).all()
            or (cuts < 0).any()
        ):
            raise ValueError("Invalid calibrated profile or wrong product/backbone")
        return bank, dict(zip(rules, cuts, strict=True)), active


def save_calibrated(
    path, bank, active, cuts, category, model_sha256, shots, layout, policy, percent
):
    np.savez(
        path,
        category=category,
        model_sha256=model_sha256,
        shots=shots,
        layout=layout,
        policy=policy,
        percent=percent,
        rules=list(cuts),
        limits=list(cuts.values()),
        active=active,
        vectors=bank.vectors,
        counts=bank.counts,
    )
    ref, loaded, mask = load_calibrated(path, category, model_sha256)
    if (
        not np.array_equal(mask, active)
        or loaded != cuts
        or not np.array_equal(ref.vectors, bank.vectors)
        or not np.array_equal(ref.counts, bank.counts)
    ):
        raise ValueError("Profile reload changed")


def read_cache(root, category):
    info = json.loads((root / f"{category}.json").read_text())
    arr = np.load(root / f"{category}.npy", mmap_mode="r", allow_pickle=False)
    if (
        info["category"] != category
        or arr.shape != (len(info["ids"]), 256, 384)
        or arr.dtype != np.float32
        or len(set(info["ids"])) != len(arr)
        or set(info["ids"]) != set(info["sha256"])
    ):
        raise ValueError("Cache mismatch")
    return info, dict(zip(info["ids"], arr, strict=True))


def verify_split(data, category, meta, extra):
    base = data / category
    if (
        meta["category"] != category
        or extra["category"] != category
        or set(extra["sha256"]) != set(extra["ids"])
        or meta["splits"] != splits(data, category)
        or extra["ids"] != unused(base, meta["splits"])
        or meta["model_sha256"] != extra["model_sha256"]
        or set(meta["ids"]).intersection(extra["ids"])
        or set(meta["sha256"].values()).intersection(extra["sha256"].values())
    ):
        raise ValueError("Holdout, fit, calibration or model mismatch")


def score(maps, active):
    values = [POST._postprocess(m * active, (224, 224))[0] for m in maps]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite anomaly scores")
    return np.asarray(values), scale(maps, active)


def measure(args, category, seed):
    meta, lookup = read_cache(args.cache, category)
    extra, hold = read_cache(args.holdout, category)
    verify_split(args.data, category, meta, extra)
    tests = sorted(k for k in lookup if k.startswith("test/"))
    split = meta["splits"][str(seed)]
    cal = split["calibration"]
    folded = category == "screw"
    root = args.out / category
    for folder in ("all", "foreground"):
        (root / folder).mkdir(exist_ok=True, parents=True)
    for shots in (4, 1, 2):
        fit = split["fit"][:shots]
        normals = np.stack([lookup[k] for k in fit])
        tiles = []
        for k in fit:
            src = args.data / category / k
            if sha256(src.read_bytes()).hexdigest() != meta["sha256"][k]:
                raise ValueError(f"Fit file changed: {k}")
            tiles.append(prepare(load_image(src), category)[0])
        masks = {"all": np.ones((16, 16), bool), "foreground": foreground(tiles)}
        for layout, policy, percent in configs(shots):
            tag = name(seed, shots, layout, policy, percent)
            bank = (
                allocate(normals, policy, 2)
                if layout == "cell"
                else allocate_tiles(normals, policy, percent)
            )
            cal_maps = np.stack([bank.distance(lookup[k], folded) for k in cal])
            recorded = {}
            for mode, active in masks.items():
                scores, scales = score(cal_maps, active)
                cuts = limits(scores, scales)
                path = root / mode / (tag + ".npz")
                save_calibrated(
                    path,
                    bank,
                    active,
                    cuts,
                    category,
                    meta["model_sha256"],
                    shots,
                    layout,
                    policy,
                    percent,
                )
                recorded[mode + "_cal"] = [scores, scales]

            # The two modes share raw distances. Lock all limits before evaluating.
            hold_maps = np.stack([bank.distance(hold[k], folded) for k in extra["ids"]])
            maps = np.stack([bank.distance(lookup[k], folded) for k in tests])
            for mode, active in masks.items():
                recorded[mode + "_hold"] = score(hold_maps, active)
                recorded[mode + "_test"] = score(maps, active)
            np.savez(
                root / (tag + ".npz"),
                ids=tests,
                holdout=extra["ids"],
                fit=fit,
                calibration=cal,
                maps=maps,
                **recorded,
            )
            print(category, tag, len(tests), len(hold), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cache", "holdout", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [pool.submit(measure, a, c, s) for c in ("screw", "capsule") for s in DEFAULT_SEEDS]
        for job in jobs:
            job.result()
