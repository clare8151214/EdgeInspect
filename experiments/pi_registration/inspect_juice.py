"""Run the packaging consistency check and pair with previously measured Pi PCA scores."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from edgead.metrics import image_auroc
from experiments.pi_registration.juice import describe, JuiceReference


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    prior = json.loads((args.prior / "metadata.json").read_text())
    with np.load(args.input, allow_pickle=False) as z:
        images = dict(zip(z["ids"].tolist(), z["images"], strict=True))
        splits = json.loads(str(z["splits"]))
        if str(z["source_sha256"]) != prior["inputs_sha256"]:
            raise ValueError("Previous and current input packs differ")
    scores = {
        (r["seed"], r["image"]): float(r["baseline"]) for r in read(args.prior / "scores.csv")
    }
    original = {
        r["seed"]: float(r["threshold"])
        for r in read(args.prior / "metrics.csv")
        if r["condition"] == "clean" and r["recipe"] == "baseline"
    }
    features = {k: describe(v) for k, v in images.items() if k.startswith("train/good/")}
    keys = sorted(k for k in images if k.startswith(("validation/", "test/")))
    rows, summary, timing = [], [], []
    for seed, split in splits.items():
        if any(split[group] != prior["splits"][seed][group] for group in ("fit", "calibration")):
            raise ValueError("Mismatched training images")
        for shot, key in ((4, "fit"), (16, "fit16")):
            model = JuiceReference.fit(features, split[key], split["calibration"])
            path = args.out / f"logic-{shot}-{seed}.npz"
            model.save(path)
            ref = JuiceReference.load(path)
            if not np.isfinite(ref.threshold) or ref.threshold <= 0:
                raise ValueError("Invalid rule threshold")
            results = []
            times = []
            for k in keys:
                start = perf_counter_ns()
                value, parts = ref.predict(describe(images[k]))
                times.append((perf_counter_ns() - start) / 1e6)
                pca = scores[seed, k] / original[seed]
                logic = value / ref.threshold
                results.append(
                    dict(
                        image=k,
                        seed=seed,
                        normal_examples=shot,
                        pca=pca,
                        logic=logic,
                        combined=max(pca, logic),
                        logic_threshold=ref.threshold,
                        **parts,
                    )
                )
            rows.extend(results)
            timing.append(
                dict(
                    seed=seed,
                    normal_examples=shot,
                    ms_p50=float(np.median(times)),
                    ms_p95=float(np.percentile(times, 95)),
                    template_bytes=sum(a.nbytes for a in ref.templates.values()),
                )
            )
            for method in ["pca", "logic", "combined"] if shot == 4 else ["logic", "combined"]:
                vals = np.array([r[method] for r in results])
                for kind in ("logical_anomalies", "structural_anomalies", "all"):
                    normal = np.array([k.startswith("test/good/") for k in keys])
                    val = np.array([k.startswith("validation/good/") for k in keys])
                    bad = np.array(
                        [
                            k.startswith("test/")
                            and "/good/" not in k
                            and (kind == "all" or k.split("/")[1] == kind)
                            for k in keys
                        ]
                    )
                    use = bad | normal
                    if not np.all(np.isfinite(vals)) or not all(
                        (bad.any(), val.any(), normal.any())
                    ):
                        raise ValueError("Invalid predictions or labels")
                    summary.append(
                        dict(
                            seed=seed,
                            method=method,
                            subset=kind,
                            pca_shots=4 if method != "logic" else 0,
                            logic_shots=shot if method != "pca" else 0,
                            defects=int(bad.sum()),
                            normals=int(normal.sum()),
                            tp=int((vals[bad] > 1).sum()),
                            fn=int((vals[bad] <= 1).sum()),
                            fp=int((vals[normal] > 1).sum()),
                            val_normals=int(val.sum()),
                            val_fp=int((vals[val] > 1).sum()),
                            image_auroc=image_auroc(bad[use], vals[use]),
                        )
                    )
            print(seed, shot, "complete", flush=True)
    write(args.out / "scores.csv", rows)
    write(args.out / "metrics.csv", summary)
    write(args.out / "timing.csv", timing)
    (args.out / "splits.json").write_text(json.dumps(splits, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("input", "out", "prior"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
