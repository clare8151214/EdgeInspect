"""Collect the fitted, normal-only Pi references for single-image use."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copy2


def collect(work, calibrated, refs, out):
    for name in ("bottle", "screw", "juice"):
        (out / name).mkdir(parents=True, exist_ok=True)
    with (work / "screw/scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    cutoffs = {}
    for s in (11, 22, 33):
        values = {
            float(r["threshold"])
            for r in rows
            if r["layout"] == "folded" and r["method"] == "local" and int(r["seed"]) == s
        }
        if len(values) != 1:
            raise ValueError("Ambiguous local threshold")
        cutoffs[str(s)] = values.pop()
        copy2(calibrated / f"bottle-{s}.npz", out / "bottle")
        copy2(work / f"screw/folded-{s}.npz", out / "screw")
        copy2(work / f"screw/folded-{s}-bank.npy", out / "screw")
        copy2(refs / f"juice_bottle-{s}-baseline.npz", out / "juice")
        for shot in (4, 16):
            for suffix in ("", "-cal64"):
                copy2(work / f"juice/logic-{shot}-{s}{suffix}.npz", out / "juice")
    (out / "screw/local.json").write_text(json.dumps(cutoffs, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "calibrated", "references", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    collect(args.work, args.calibrated, args.references, args.out)
