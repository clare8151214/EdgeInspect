"""Evaluate frozen E7 scores. This is the only E7 stage that reads defect masks."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from edgead.data import DEFAULT_SEEDS, load_mask, test_samples
from edgead.metrics import PixelAUROC, image_auroc
from experiments.pi_registration.evaluate import grid, restore_panels
from experiments.pi_robustness.head import POST
from experiments.rq3.bank import CONFIGS

SMALL = 0.003


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_interval(uniform, adaptive, small, good, draws=10000):
    """Stratified paired bootstrap of the mean within-seed AUC difference."""

    def wins(scores):
        delta = scores[:, small, None] - scores[:, None, good]
        return ((delta > 0) + 0.5 * (delta == 0)).mean(axis=0)

    # Each test item has the same bootstrap multiplicity across all seeds and policies.
    change = wins(adaptive) - wins(uniform)
    rng = np.random.default_rng(2026)
    n, m = change.shape
    positive = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    negative = rng.multinomial(m, np.full(m, 1 / m), size=draws)
    sampled = ((positive @ change) * negative).sum(axis=1) / (n * m)
    return change.mean(), *np.quantile(sampled, [0.025, 0.975])


def ground_truth(data, category, meta):
    base = data / category
    for k, digest in meta["sha256"].items():
        if sha256((base / k).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Image mismatch: {k}")
    samples = test_samples(data, category)
    keys = [t.image.relative_to(base).as_posix() for t in samples]
    if keys != sorted(k for k in meta["ids"] if k.startswith("test/")):
        raise ValueError("Test set changed")
    masks, areas, sizes = [], [], []
    for t in samples:
        with Image.open(t.image) as im:
            sizes.append(im.size)
        raw = load_mask(t.mask, sizes[-1]) if t.label else None
        masks.append(grid(raw, 128, True) if t.label else None)
        if t.label and not masks[-1].any():
            raise ValueError(f"Empty mask: {t.mask}")
        areas.append(float(raw.mean()) if t.label else 0.0)
    return keys, masks, np.array(areas), sizes


def evaluate(args, category):
    meta = json.loads((args.cache / f"{category}.json").read_text())
    folded = category == "screw"
    previous = args.prior / ("pi-registration" if folded else "pi-robustness") / category
    old = json.loads((previous / "metadata.json").read_text())
    if meta["category"] != category or meta["model_sha256"] != old["model_sha256"]:
        raise ValueError("Product or backbone changed")
    masked = args.unmasked is not None
    if folded and not masked:
        with (previous / "scores.csv").open() as f:
            baseline = {
                (r["seed"], r["image"]): (float(r["score"]), float(r["threshold"]))
                for r in csv.DictReader(f)
                if r["method"] == "local" and r["layout"] == "folded"
            }
    keys, masks, areas, sizes = ground_truth(args.data, category, meta)
    good = areas == 0
    small = (areas > 0) & (areas <= SMALL)
    if not (good.any() and small.any()):
        raise ValueError("Missing small defects or normals")
    dest = args.out / category
    dest.mkdir(exist_ok=True, parents=True)
    rows, metrics, allocations, comparisons = [], [], [], []
    stack = []
    for s in DEFAULT_SEEDS:
        seed = str(s)
        split = meta["splits"][seed]
        if (
            split["fit"] != old["splits"][seed]["fit"]
            or split["calibration"][:8] != old["splits"][seed]["calibration"]
        ):
            raise ValueError("Previous split changed")
        with np.load(args.scores / category / f"run-{s}.npz", allow_pickle=False) as z:
            if z["ids"].tolist() != keys or str(z["configs"]) != json.dumps(CONFIGS):
                raise ValueError("Unpaired scores")
            stack.append(z["scores"])
            maps = z["maps"]
            thresholds = z["thresholds"]
            times = z["ms"]
            layout = z["counts"]
            if masked != ("active" in z):
                raise ValueError(
                    "For foreground runs, supply --unmasked with original score directory"
                )
            active = z["active"] if masked else np.ones((16, 16), bool)
        if masked:
            with np.load(args.unmasked / category / f"run-{s}.npz", allow_pickle=False) as control:
                if (
                    control["ids"].tolist() != keys
                    or not np.array_equal(control["counts"], layout)
                    or not np.array_equal(control["maps"] * active, maps)
                ):
                    raise ValueError("The foreground run changed more than the activity mask")
        for j, (policy, k) in enumerate(CONFIGS):
            scores = stack[-1][j]
            cut8, cut64 = thresholds[j]
            counts = layout[j]
            if counts.sum() != k * 256 or counts.min() < 1 or counts.max() > 4:
                raise ValueError("Inconsistent memory budget")
            tag = dict(seed=s, policy=policy, vectors=k * 256)
            allocations.append(
                dict(
                    **tag,
                    counts="".join(map(str, counts.tolist())),
                    active="".join(map(str, active.ravel().astype(int).tolist())),
                )
            )
            hit = np.zeros(len(keys), bool)
            with PixelAUROC() as pixel:
                for i, key in enumerate(keys):
                    score, heat = POST._postprocess(maps[j, i], (224, 224))
                    if not np.isclose(score, scores[i], rtol=2e-6, atol=1e-7):
                        raise ValueError("Pi score differs from map")
                    if (
                        not masked
                        and folded
                        and policy == "full"
                        and not np.allclose(
                            baseline[seed, key], (scores[i], cut8), rtol=2e-6, atol=1e-7
                        )
                    ):
                        raise ValueError(f"Original screw score changed: {s}, {key}")
                    if good[i] or small[i]:
                        if folded:
                            heat, _ = restore_panels(heat, meta["geometry"][key], sizes[i])
                        else:
                            heat = grid(heat, 128)
                        pixel.add(heat, masks[i])
                        if small[i]:
                            hit[i] = masks[i].flat[heat.argmax()]
                    rows.append(
                        dict(
                            **tag,
                            image=key,
                            area=areas[i],
                            score=scores[i],
                            anomaly8=int(scores[i] > cut8),
                            anomaly64=int(scores[i] > cut64),
                            small_peak_hit=int(hit[i]) if small[i] else "",
                            score_ms=times[j, i],
                        )
                    )
                pixel_auc = pixel.compute()
            # ROC diagnostic only. Test normals never enter a deployed threshold.
            limit = np.sort(scores[good])[::-1][int(0.05 * good.sum())]
            metrics.append(
                dict(
                    **tag,
                    bank_bytes=int(counts.sum()) * 384 * 4
                    + counts.nbytes
                    + (active.nbytes if masked else 0),
                    normals=int(good.sum()),
                    small=int(small.sum()),
                    defects=int((~good).sum()),
                    small_auc=image_auroc(small[good | small], scores[good | small]),
                    all_auc=image_auroc(~good, scores),
                    small_pixel_auc=pixel_auc,
                    small_peak_hits=int(hit.sum()),
                    small_tp_fpr05=int((scores[small] > limit).sum()),
                    fp_fpr05=int((scores[good] > limit).sum()),
                    threshold8=cut8,
                    small_tp8=int((scores[small] > cut8).sum()),
                    tp8=int((scores[~good] > cut8).sum()),
                    fp8=int((scores[good] > cut8).sum()),
                    threshold64=cut64,
                    small_tp64=int((scores[small] > cut64).sum()),
                    tp64=int((scores[~good] > cut64).sum()),
                    fp64=int((scores[good] > cut64).sum()),
                    score_ms_p50=np.median(times[j]),
                    score_ms_p95=np.percentile(times[j], 95),
                )
            )
    stack = np.stack(stack)
    for k in (2, 3):
        a, b = [CONFIGS.index((method, k)) for method in ("uniform", "adaptive")]
        delta, low, high = paired_interval(stack[:, a], stack[:, b], small, good)
        comparisons.append(dict(vectors=k * 256, small_auc_delta=delta, ci_low=low, ci_high=high))
    write(dest / "metrics.csv", metrics)
    write(dest / "scores.csv", rows)
    write(dest / "paired.csv", comparisons)
    write(dest / "allocation.csv", allocations)
    info = {k: v for k, v in meta.items() if k not in ("sha256", "geometry", "ids")}
    info["sources_sha256"] = sha256(json.dumps(meta["sha256"], sort_keys=True).encode()).hexdigest()
    info["small_max_area"] = SMALL
    info["foreground"] = masked
    (dest / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")
    print(category, len(keys), small.sum(), good.sum(), comparisons, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cache", "scores", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--unmasked", type=Path, help="Reference scores without the training-only foreground mask"
    )
    p.add_argument("--prior", type=Path, default=Path("results"))
    p.add_argument(
        "--categories", choices=("screw", "capsule"), nargs="+", default=["screw", "capsule"]
    )
    args = p.parse_args()
    for category in args.categories:
        evaluate(args, category)
