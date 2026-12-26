"""Reproduce the threshold scale choice on original 4-shot calibration normals only."""

import argparse
import csv
from pathlib import Path

import numpy as np

from edgead.data import DEFAULT_SEEDS
from experiments.pi_robustness.head import POST
from experiments.rq3.calibration import ALPHA, EPS, predictive_limit
from experiments.rq3.score import load_profile
from experiments.rq3.shots import read_cache


def study(cache, foreground, out):
    rng = np.random.default_rng(234)
    split = np.stack([rng.permutation(64) for _ in range(1000)])
    rows = []
    for category in ("screw", "capsule"):
        meta, lookup = read_cache(cache, category)
        for seed in DEFAULT_SEEDS:
            bank, _, active = load_profile(
                foreground / category / f"{seed}-adaptive-2.npz", category, meta["model_sha256"]
            )
            keys = meta["splits"][str(seed)]["calibration"]
            maps = np.stack([bank.distance(lookup[k], category == "screw") * active for k in keys])
            y = np.array([POST._postprocess(m, (224, 224))[0] for m in maps])
            for exponent in (0, 0.5, 1):
                for q in (90,) if exponent == 0 else (80, 90, 95):
                    bulk = np.quantile(maps[:, active], q / 100, axis=1)
                    ratio = (y / np.maximum(EPS, bulk) ** exponent)[split]
                    limit = predictive_limit(ratio[:, :8])
                    fpr = (ratio[:, 8:] > limit[:, None]).mean(axis=1)
                    rows.append(
                        dict(
                            category=category,
                            seed=seed,
                            exponent=exponent,
                            percentile=q,
                            mean_fpr=fpr.mean(),
                            mean_absolute_gap=np.abs(fpr - ALPHA).mean(),
                        )
                    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "foreground", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    study(a.cache, a.foreground, a.out)
