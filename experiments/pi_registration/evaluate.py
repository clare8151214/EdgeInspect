"""Audit the Pi runs, including localization back in the camera frame."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from edgead.data import load_mask
from edgead.metrics import PixelAUROC
from experiments.pi_registration.align import translate
from experiments.pi_registration.bottle import shifted
from experiments.pi_robustness.head import POST
from firmware.subspace_s3.validate_transfer import metrics


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def counts(rows):
    return metrics(
        ["/good/" not in r["image"] for r in rows],
        [float(r["score"]) for r in rows],
        float(rows[0]["threshold"]),
    )


def restore_panels(heat, geometry, size):
    """Sample the two panels in sensor space and take max where they overlap."""
    w, h = size
    y, x = np.mgrid[:128, :128]
    target = np.stack([(x.ravel() + 0.5) * w / 128, (y.ravel() + 0.5) * h / 128, np.ones(128**2)])
    restored = np.zeros((128, 128), np.float32)
    covered = np.zeros_like(restored, bool)
    for i, matrix in enumerate(geometry):
        inv = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))
        u, v, _ = inv @ target
        use = (u >= 0) & (u < 224) & (v >= 0) & (v < 112)
        values = map_coordinates(
            heat[112 * i : 112 * (i + 1)], [v - 0.5, u - 0.5], order=1, mode="nearest"
        )
        np.maximum(restored, np.where(use, values, 0).reshape(128, 128), out=restored)
        covered |= use.reshape(128, 128)
    return restored, covered


def grid(x, side, mask=False):
    mode = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
    return np.asarray(Image.fromarray(x).resize((side, side), mode))


def evaluate(args):
    cat = args.category
    bottle = cat == "bottle"
    source = args.work / cat
    out = args.out / cat
    out.mkdir(parents=True, exist_ok=True)
    records = read(source / "scores.csv")
    metadata = json.loads((source / "metadata.json").read_text())
    previous = json.loads((args.prior / cat / "metadata.json").read_text())
    for field in ("inputs_sha256", "model_sha256"):
        if previous[field] != metadata[field]:
            raise ValueError(f"Changed {field}")
    if not bottle and previous["splits"] != metadata["splits"]:
        raise ValueError("Changed split")
    frozen = {
        (r["image"], r["condition"], r["seed"]): float(r["augment" if bottle else "baseline"])
        for r in read(args.prior / cat / "scores.csv")
    }
    cutoffs = {
        (r["condition"], r["seed"]): float(r["threshold"])
        for r in read(args.prior / cat / ("calibration.csv" if bottle else "metrics.csv"))
        if bottle or r["recipe"] == "baseline"
    }
    patches = np.load(source / "patches.npz", allow_pickle=False)["maps"]
    if args.stress:
        if not bottle:
            raise ValueError("Additional shift conditions are only available for bottle")
        stress = source / "stress"
        meta = json.loads((stress / "metadata.json").read_text())
        for field in ("inputs_sha256", "model_sha256", "seeds", "arch", "torch"):
            if meta[field] != metadata[field]:
                raise ValueError(f"Stress run differs in {field}")
        metadata["stress_sampled_temp_c"] = meta["sampled_temp_c"]
        extra = read(stress / "scores.csv")
        if {r["condition"] for r in extra} != {"bright_shift", "blur_shift"}:
            raise ValueError("Incorrect stress conditions")
        with np.load(stress / "patches.npz", allow_pickle=False) as saved:
            patches = np.concatenate([patches, saved["maps"]])
        records.extend(extra)
    truth = {}
    for path in sorted((args.data / cat / "test").glob("*/*.png")):
        key = path.relative_to(args.data / cat).as_posix()
        with Image.open(path) as im:
            size = im.size
        mask = None
        if path.parent.name != "good":
            m = args.data / cat / "ground_truth" / path.parent.name / (path.stem + "_mask.png")
            mask = load_mask(m, size)
        truth[key] = dict(
            size=size,
            mask=grid(mask, 224 if bottle else 128, True) if mask is not None else None,
            area=float(mask.mean()) if mask is not None else None,
        )
    geometry = None if bottle else json.loads((source / "geometry.json").read_text())
    groups = defaultdict(list)
    matched = 0
    for r, m in zip(records, patches, strict=True):
        cond = r["condition"] if bottle else r["layout"]
        if (bottle and r["method"] == "raw" and cond in ("clean", "shift")) or (
            not bottle and r["layout"] == "raw" and r["method"] == "pca"
        ):
            tag = cond if bottle else "clean"
            if (
                float(r["score"]) != frozen[r["image"], tag, r["seed"]]
                or float(r["threshold"]) != cutoffs[tag, r["seed"]]
            ):
                raise ValueError("Baseline score or cutoff changed")
            matched += 1
        if int(r["anomaly"]) != (float(r["score"]) > float(r["threshold"])):
            raise ValueError("Inconsistent decision")
        groups[cond, r["method"], r["seed"]].append((r, m))
    if matched != len(truth) * (6 if bottle else 3) or len(groups) != (
        (30 if args.stress else 18) if bottle else 12
    ):
        raise ValueError("Incomplete paired experiment")
    summary, subsets = [], []
    for (cond, method, seed), cases in groups.items():
        if set(r["image"] for r, _ in cases) != truth.keys() or len(cases) != len(truth):
            raise ValueError("Unpaired data")
        rows = [r for r, _ in cases]
        coverage = []
        with PixelAUROC(args.work) as pix:
            for r, m in cases:
                recovered, heat = POST._postprocess(m, (224, 224))
                if not np.isclose(recovered, float(r["score"]), rtol=2e-6, atol=1e-7):
                    raise ValueError("Residual mismatch")
                t = truth[r["image"]]
                mask = t["mask"]
                if bottle:
                    if method == "registered":
                        heat = translate(heat, int(r["estimated_dx"]), int(r["estimated_dy"]), 0.0)
                    if mask is not None:
                        mask = grid(shifted(mask, int(r["dx"]), int(r["dy"])), 128, True)
                    heat = grid(heat, 128)
                elif cond == "folded":
                    heat, covered = restore_panels(heat, geometry[r["image"]], t["size"])
                    if mask is not None:
                        coverage.append(covered[mask].mean())
                else:
                    heat = grid(heat, 128)
                pix.add(heat, mask)
            pixel = pix.compute()
        summary.append(
            dict(
                condition=cond,
                method=method,
                seed=seed,
                **counts(rows),
                pixel_auroc_128=pixel,
                mask_coverage_min=min(coverage) if coverage else None,
            )
        )
        if not bottle:
            for subset in ["small", *sorted({Path(k).parent.name for k in truth} - {"good"})]:
                selected = [
                    r
                    for r in rows
                    if "/good/" in r["image"]
                    or (
                        truth[r["image"]]["area"] <= 0.003
                        if subset == "small"
                        else Path(r["image"]).parent.name == subset
                    )
                ]
                subsets.append(
                    dict(layout=cond, method=method, seed=seed, subset=subset, **counts(selected))
                )
    if bottle:
        # Registration and extraction each ran once per image regardless of reference count.
        distinct = [r for r in records if r["method"] == "registered" and r["seed"] == "11"]
        if args.stress:
            extra = [r for r in distinct if r["condition"].endswith("_shift")]
            metadata["stress_frames"] = len(extra)
            metadata["stress_review"] = sum(int(r["review"]) for r in extra)
            metadata["stress_align_ms_p50"] = float(
                np.median([float(r["align_ms"]) for r in extra])
            )
            distinct = [r for r in distinct if not r["condition"].endswith("_shift")]
        clean = {r["image"]: r for r in distinct if r["condition"] == "clean"}
        timing = [float(r["align_ms"]) for r in distinct]
        error = []
        for r in distinct:
            if r["condition"] != "clean":
                before = clean[r["image"]]
                error.append(
                    max(
                        abs(int(r["estimated_" + k]) - int(before["estimated_" + k]) - int(r[k]))
                        for k in ("dx", "dy")
                    )
                )
        metadata.update(
            frames=len(timing),
            review=sum(int(r["review"]) for r in distinct),
            align_ms_p50=float(np.median(timing)),
            align_ms_p95=float(np.percentile(timing, 95)),
            extract_ms_p50=float(np.median([float(r["extract_ms"]) for r in distinct])),
            exact_relative_offsets=error.count(0),
            shifted_frames=len(error),
        )
    metadata["matched_previous"] = matched
    write(out / "scores.csv", records)
    write(
        out / "metrics.csv", sorted(summary, key=lambda r: (r["condition"], r["method"], r["seed"]))
    )
    if subsets:
        write(out / "subsets.csv", subsets)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("category", choices=("bottle", "screw"))
    p.add_argument("--stress", action="store_true", help="Include bottle/stress results")
    p.add_argument("--prior", type=Path, default=Path("results/pi-robustness"))
    for key in ("data", "work", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    evaluate(p.parse_args())
