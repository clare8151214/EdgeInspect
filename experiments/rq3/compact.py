"""Prune unreachable references after foreground selection and verify on every Pi test map."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.pi_robustness.head import POST
from experiments.rq3.bank import CONFIGS
from experiments.rq3.score import load_profile


def verify(cache, source, out, category):
    dest = out / category
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads((cache / f"{category}.json").read_text())
    sha = meta["model_sha256"]
    features = np.load(cache / f"{category}.npy", mmap_mode="r", allow_pickle=False)
    lookup = dict(zip(meta["ids"], features, strict=True))
    folded = category == "screw"
    results = []
    for seed in meta["splits"]:
        with np.load(source / category / f"run-{seed}.npz", allow_pickle=False) as data:
            ids = data["ids"].tolist()
            if (
                ids != sorted(k for k in lookup if k.startswith("test/"))
                or str(data["configs"]) != json.dumps(CONFIGS)
                or "active" not in data
            ):
                raise ValueError("Expected matched foreground experiment")
            scores = data["scores"]
            maps = data["maps"]
            cuts = data["thresholds"]
            active = data["active"]
        for j, (policy, k) in enumerate(CONFIGS):
            if (policy, k) not in (("full", 4), ("adaptive", 2)):
                continue
            name = f"{seed}-{policy}-{k}.npz"
            bank, thresholds, mask = load_profile(source / category / name, category, sha)
            if not np.array_equal(active, mask) or not np.array_equal(thresholds, cuts[j]):
                raise ValueError("Unpaired foreground profile")
            compact = bank.compact(active, folded)
            np.savez(
                dest / name,
                vectors=compact.vectors,
                counts=compact.counts,
                active=active,
                thresholds=thresholds,
                category=category,
                model_sha256=sha,
            )
            saved, limits, keep = load_profile(dest / name, category, sha)
            if not np.array_equal(limits, thresholds):
                raise ValueError("Cutoffs changed")
            elapsed = []
            for i, key in enumerate(ids):
                t = perf_counter_ns()
                residual = saved.distance(lookup[key], folded) * keep
                score = POST._postprocess(residual, (224, 224))[0]
                elapsed.append((perf_counter_ns() - t) / 1e6)
                if not np.array_equal(residual, maps[j, i]) or score != scores[j, i]:
                    raise ValueError(f"Compaction changed output: {category}, {name}, {key}")
            results.append(
                dict(
                    category=category,
                    seed=seed,
                    policy=policy,
                    active_cells=int(active.sum()),
                    retained_cells=int((saved.counts > 0).sum()),
                    original_vectors=len(bank.vectors),
                    retained_vectors=len(saved.vectors),
                    bank_bytes=saved.nbytes + keep.nbytes,
                    identical_maps_and_scores=len(ids),
                    score_ms_p50=float(np.median(elapsed)),
                )
            )
            print(category, name, len(saved.vectors), len(ids), flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "foreground", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    rows = []
    for category in ("screw", "capsule"):
        rows.extend(verify(a.cache, a.foreground, a.out, category))
    with (a.out / "verified.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
