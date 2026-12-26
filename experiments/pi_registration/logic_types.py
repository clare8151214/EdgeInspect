"""Group the already-frozen predictions by LOCO logical mask categories."""

import argparse
import json
from pathlib import Path

from PIL import Image

from experiments.pi_registration.inspect_juice import read, write


def summarize(root, report):
    labels = {
        d["pixel_value"]: d["defect_name"]
        for d in json.loads((root / "defects_config.json").read_text())
    }
    scores = read(report / "scores.csv")
    cut = {
        (r["seed"], r["logic_shots"]): float(r["threshold"])
        for r in read(report / "calibration64.csv")
    }
    subset = {}
    for folder in sorted((root / "ground_truth/logical_anomalies").iterdir()):
        names = set()
        for path in folder.glob("*.png"):
            with Image.open(path) as mask:
                names.update(labels[v] for count, v in mask.getcolors() if v)
        if not names:
            raise ValueError(folder)
        subset["test/logical_anomalies/" + folder.name + ".png"] = " + ".join(sorted(names))
    rows = []
    for name in sorted(set(subset.values())):
        for seed in ("11", "22", "33"):
            batch = [r for r in scores if r["seed"] == seed and subset.get(r["image"]) == name]
            small = [r for r in batch if r["normal_examples"] == "4"]
            large = [r for r in batch if r["normal_examples"] == "16"]
            if len(large) != list(subset.values()).count(name) or len(small) != len(large):
                raise ValueError("LOCO image list changed")
            rows.append(
                dict(
                    type=name,
                    seed=seed,
                    images=len(large),
                    pca4_tp=sum(float(r["pca"]) > 1 for r in small),
                    logic4_tp=sum(float(r["logic"]) > 1 for r in small),
                    logic16_tp=sum(float(r["logic"]) > 1 for r in large),
                    logic16_cal64_tp=sum(
                        float(r["logic"]) * float(r["logic_threshold"]) > cut[seed, "16"]
                        for r in large
                    ),
                )
            )
    write(report / "logical_types.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    summarize(args.root, args.report)
