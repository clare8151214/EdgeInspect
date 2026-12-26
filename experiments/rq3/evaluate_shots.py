"""Check Pi scores and compare thresholds and budgets after freezing all profiles."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from edgead.data import DEFAULT_SEEDS, DEFAULT_SHOTS
from edgead.metrics import PixelAUROC, image_auroc
from experiments.pi_registration.evaluate import grid, restore_panels
from experiments.pi_robustness.head import POST
from experiments.rq3.calibration import (
    ALPHA,
    RULES,
    fit_limit,
    limits,
    raw_cutoff,
    sample_size,
    scale,
    triage,
)
from experiments.rq3.evaluate import SMALL, ground_truth, paired_interval, write
from experiments.rq3.shots import configs, load_calibrated, name, verify_split


def localization(category, meta, truth, maps, scores, small):
    keys, masks, _, sizes = truth
    hits = 0
    with PixelAUROC() as pixel:
        for i, key in enumerate(keys):
            value, heat = POST._postprocess(maps[i], (224, 224))
            if not np.isclose(value, scores[i], rtol=2e-6, atol=1e-7):
                raise ValueError("Pi score differs from map")
            if small[i] or masks[i] is None:
                if category == "screw":
                    heat, _ = restore_panels(heat, meta["geometry"][key], sizes[i])
                else:
                    heat = grid(heat, 128)
                pixel.add(heat, masks[i])
                if small[i]:
                    hits += int(masks[i].flat[heat.argmax()])
        return pixel.compute(), hits


def resample(cal, hold, draws=1000):
    """Same random subsets for every bank. No holdout signs enter the cutoff."""
    rng = np.random.default_rng(234)
    idx = np.stack([rng.permutation(64)[:8] for _ in range(draws)])
    for rule in ("legacy8", "log8", "adaptive8"):
        limit = fit_limit(rule, cal[0, idx], cal[1, idx])
        y = hold[0] / hold[1] if rule == "adaptive8" else hold[0]
        fprs = (y > limit[:, None]).mean(axis=1)
        yield dict(
            rule=rule,
            draws=draws,
            mean_fpr=fprs.mean(),
            mean_absolute_gap=np.abs(fprs - ALPHA).mean(),
            p05=np.quantile(fprs, 0.05),
            p95=np.quantile(fprs, 0.95),
        )


def performance(rule, limit, hold, test, good, small):
    alarm = test[0] > raw_cutoff(rule, limit, test[1])
    held = hold[0] > raw_cutoff(rule, limit, hold[1])
    return dict(
        rule=rule,
        limit=limit,
        hold_fp=int(held.sum()),
        hold_fpr=held.mean(),
        fp=int(alarm[good].sum()),
        fpr=alarm[good].mean(),
        small_tp=int(alarm[small].sum()),
        small_recall=alarm[small].mean(),
        tp=int(alarm[~good].sum()),
        recall=alarm[~good].mean(),
    )


def ranking(values, good, small):
    # ROC-only operating point. It is never passed to the inference code.
    cut = np.sort(values[good])[::-1][int(ALPHA * good.sum())]
    return dict(
        small_auc=image_auroc(small[good | small], values[good | small]),
        all_auc=image_auroc(~good, values),
        roc_recall=(values[small] > cut).mean(),
        roc_fpr=(values[good] > cut).mean(),
    )


def prior_scores(root, mode, category):
    with (root / mode / category / "scores.csv").open() as f:
        return {
            (int(r["seed"]), r["policy"], r["image"]): (
                float(r["score"]),
                int(r["anomaly8"]),
                int(r["anomaly64"]),
            )
            for r in csv.DictReader(f)
            if r["vectors"] in ("1024", "512")
        }


def check_run(z, split, shots, keys, extra):
    for field, ordered in dict(
        ids=keys, fit=split["fit"][:shots], calibration=split["calibration"], holdout=extra["ids"]
    ).items():
        if z[field].tolist() != ordered:
            raise ValueError(f"Mismatch in {field}")


def summarize(rows, group, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group)].append(row)
    for key, values in groups.items():
        if sorted(r["seed"] for r in values) != list(DEFAULT_SEEDS):
            raise ValueError("Missing or duplicated seed")
        data = dict(zip(group, key, strict=True))
        for k in fields:
            data[k] = np.mean([r[k] for r in values])
        if "hold_fpr" in fields:
            fprs = np.array([r["hold_fpr"] for r in values])
            data.update(
                hold_min=fprs.min(),
                hold_max=fprs.max(),
                hold_mean_absolute_gap=np.abs(fprs - ALPHA).mean(),
            )
        yield data


def evaluate(args, category, out):
    meta = json.loads((args.cache / f"{category}.json").read_text())
    extra = json.loads((args.holdout / f"{category}.json").read_text())
    verify_split(args.data, category, meta, extra)
    for k, digest in extra["sha256"].items():
        if sha256((args.data / category / k).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Holdout file changed: {k}")
    truth = ground_truth(args.data, category, meta)
    keys, _, areas, _ = truth
    good, small = areas == 0, (areas > 0) & (areas <= SMALL)
    root = args.runs / category
    predictions = []
    for mode in ("all", "foreground"):
        prior = prior_scores(args.prior, mode, category)
        checked = 0
        for shots in DEFAULT_SHOTS:
            stack = defaultdict(list)
            for seed in DEFAULT_SEEDS:
                split = meta["splits"][str(seed)]
                shared = None
                for layout, policy, percent in configs(shots):
                    tag = name(seed, shots, layout, policy, percent)
                    file = tag + ".npz"
                    bank, cuts, active = load_calibrated(
                        root / mode / file, category, meta["model_sha256"]
                    )
                    if (shared is not None and not np.array_equal(shared, active)) or (
                        mode == "all" and not active.all()
                    ):
                        raise ValueError("Inconsistent activity masks")
                    shared = active
                    with np.load(root / file, allow_pickle=False) as z:
                        check_run(z, split, shots, keys, extra)
                        cal, hold, test = [z[mode + "_" + key] for key in ("cal", "hold", "test")]
                        maps = z["maps"] * active
                    for v, n in zip(
                        (cal, hold, test), (64, len(extra["ids"]), len(keys)), strict=True
                    ):
                        if v.shape != (2, n) or not np.isfinite(v).all() or np.any(v[1] <= 0):
                            raise ValueError("Invalid scores or scales")
                    np.testing.assert_allclose(
                        list(cuts.values()), list(limits(*cal).values()), rtol=1e-10
                    )
                    np.testing.assert_allclose(test[1], scale(maps, active), rtol=1e-10)
                    if shots == 4 and (policy == "full" or layout == "cell"):
                        observed = np.column_stack(
                            [test[0], test[0] > cuts["legacy8"], test[0] > cuts["legacy64"]]
                        )
                        np.testing.assert_array_equal(
                            observed, [prior[seed, policy, k] for k in keys]
                        )
                        checked += len(keys)
                    info = dict(
                        category=category,
                        mode=mode,
                        shots=shots,
                        layout=layout,
                        policy=policy,
                        percent=percent,
                        vectors=len(bank.vectors),
                        seed=seed,
                    )
                    for rule in RULES:
                        out["calibration"].append(
                            dict(**info, **performance(rule, cuts[rule], hold, test, good, small))
                        )
                    for rule in ("adaptive8", "adaptive64"):
                        legacy = cuts[f"legacy{sample_size(rule)}"]
                        auto, review = triage(
                            test[0], raw_cutoff(rule, cuts[rule], test[1]), legacy
                        )
                        out["review"].append(
                            dict(
                                **info,
                                rule=rule,
                                review_all=int(review.sum()),
                                review_rate=review.mean(),
                                good_auto_fp=int(auto[good].sum()),
                                good_review=int(review[good].sum()),
                                small_auto_tp=int(auto[small].sum()),
                                small_review=int(review[small].sum()),
                                small_missed=int((~(auto | review))[small].sum()),
                            )
                        )
                    for result in resample(cal, hold):
                        out["resampling"].append(dict(**info, **result))
                    pixel, hits = localization(category, meta, truth, maps, test[0], small)
                    for kind, values in (("raw", test[0]), ("scaled", test[0] / test[1])):
                        stack[layout, percent, kind, policy].append(values)
                        out["ranking"].append(
                            dict(
                                **info,
                                score=kind,
                                bank_bytes=bank.nbytes + active.nbytes,
                                **ranking(values, good, small),
                                small_pixel_auc=pixel,
                                peak_hits=hits,
                                peak_rate=hits / small.sum(),
                            )
                        )
                    for key, value, sigma in zip(keys, *test, strict=True):
                        predictions.append(
                            dict(mode=mode, profile=tag, image=key, score=value, scale=sigma)
                        )
            for (layout, percent, kind, policy), group in stack.items():
                if policy != "adaptive":
                    continue
                delta, low, high = paired_interval(
                    np.stack(stack[layout, percent, kind, "uniform"]), np.stack(group), small, good
                )
                out["paired"].append(
                    dict(
                        category=category,
                        mode=mode,
                        shots=shots,
                        layout=layout,
                        percent=percent,
                        score=kind,
                        delta=delta,
                        ci_low=low,
                        ci_high=high,
                    )
                )
            print(category, mode, shots, flush=True)
        if checked != len(keys) * 3 * len(DEFAULT_SEEDS):
            raise ValueError("Missing original controls")
        out["audit"].append(
            dict(
                category=category,
                mode=mode,
                normals=int(good.sum()),
                defects=int((~good).sum()),
                small=int(small.sum()),
                holdout=len(extra["ids"]),
                exact_previous_scores_and_both_decisions=checked,
                model_sha256=meta["model_sha256"],
                holdout_sha256=sha256(
                    json.dumps(extra["sha256"], sort_keys=True).encode()
                ).hexdigest(),
            )
        )
    write(args.out / f"{category}-scores.csv", predictions)


def main(args):
    args.out.mkdir(exist_ok=True, parents=True)
    out = defaultdict(list)
    for category in ("screw", "capsule"):
        evaluate(args, category, out)
    group = ["category", "mode", "shots", "layout", "policy", "percent", "vectors"]
    out["summary"] = list(
        summarize(
            out["ranking"],
            group + ["score"],
            (
                "bank_bytes",
                "small_auc",
                "all_auc",
                "roc_recall",
                "roc_fpr",
                "small_pixel_auc",
                "peak_rate",
            ),
        )
    )
    out["thresholds"] = list(
        summarize(
            out["calibration"], group + ["rule"], ("hold_fpr", "fpr", "small_recall", "recall")
        )
    )
    for k, rows in out.items():
        write(args.out / (k + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "holdout", "runs", "data", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--prior", type=Path, default=Path("results/rq3-small-defect"))
    main(p.parse_args())
