"""Audit every on-device patch map and compare against simulated INT8 and the measured Pi FP32 baseline."""

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from edgead.benchmark import _fixed_grid
from edgead.data import load_mask, test_samples
from edgead.metrics import PixelAUROC, image_auroc


def postprocess(raw, size):
    # Match the deployment detector: bilinear to 224, Gaussian sigma=4, bilinear to native resolution.
    square = np.array(
        Image.fromarray(raw).resize((224, 224), Image.Resampling.BILINEAR)
    )
    return np.asarray(
        Image.fromarray(gaussian_filter(square, sigma=4)).resize(
            size, Image.Resampling.BILINEAR
        )
    )


def summarize(args):
    protocol = json.loads((args.model / "protocol.json").read_text())
    simulation = np.load(args.model / "simulated-maps.npy")
    tests = {
        s.image.relative_to(args.data).as_posix(): s
        for s in test_samples(args.data, "bottle")
    }
    board_maps = []
    rows = {}
    for file in args.measured.glob("*.csv"):
        with file.open(newline="") as stream:
            obs = list(csv.DictReader(stream))
        if len(obs) != 1 or obs[0]["image"] in rows:
            raise ValueError(f"Invalid or duplicate result {file}")
        rows[obs[0]["image"]] = obs[0]
    expected = set(protocol["test"])
    if not rows or expected != set(tests) or not set(rows).issubset(expected):
        raise ValueError("Measurements and dataset must match the model test manifest")
    complete = set(rows) == expected
    if not complete and not args.subset:
        raise ValueError(f"Expected {len(expected)} unique real test images; obtained {len(rows)}")
    seed = protocol["seed"]
    with (args.pi / f"seed-{seed}-images.csv").open(newline="") as file:
        reference = {
            r["image"]: r for r in csv.DictReader(file) if r["variant"] == "bank-10pct"
        }
    pi = next(
        r
        for r in json.loads((args.pi / f"seed-{seed}.json").read_text())["rows"]
        if r["variant"] == "bank-10pct"
    )
    labels = []
    scored = [[], []]
    obs = []
    errors = []
    map_max = 0.0
    with ExitStack() as stack:
        pixels = [stack.enter_context(PixelAUROC()) for _ in range(2)]
        for i, name in enumerate(protocol["test"]):
            if name not in rows:
                continue
            row = rows[name]
            sample = tests[name]
            labels.append(sample.label)
            assert int(row["label"]) == sample.label == int(reference[name]["label"])
            assert np.isclose(float(row["threshold"]), protocol["threshold"], atol=1e-5)
            board = np.fromfile(
                args.measured / (row["id"] + ".f32"), dtype="<f4"
            ).reshape(28, 28)
            board_maps.append(board)
            assert np.isclose(board.max(), float(row["score"]))
            sim = simulation[i]
            diff = np.abs(board - sim)
            errors.append(float(diff.mean()))
            map_max = max(map_max, float(diff.max()))
            with Image.open(sample.image) as img:
                size = img.size
            mask = load_mask(sample.mask, size) if sample.mask else None
            for j, raw in enumerate([board, sim]):
                scored[j].append(float(raw.max()))
                pixels[j].add(*_fixed_grid(postprocess(raw, size), mask, 128))
            inference = (
                int(row["pre_us"]) + int(row["cnn_us"]) + int(row["head_us"])
            ) / 1000
            obs.append(
                dict(
                    **row,
                    inference_ms=inference,
                    sim_score=float(sim.max()),
                    fp32_score=float(reference[name]["score"]),
                    fp32_decision=int(reference[name]["decision"]),
                )
            )
        results = {}
        bits = protocol.get("backbone_bits", 8)
        for j, key in enumerate([f"esp32s3_int{bits}", f"desktop_int{bits}_simulation"]):
            pred = np.asarray(scored[j]) > protocol["threshold"]
            y = np.asarray(labels, dtype=bool)
            results[key] = dict(
                image_auroc=image_auroc(labels, scored[j]) if complete else None,
                pixel_auroc_128=pixels[j].compute() if complete else None,
                tp=int(sum(pred & y)),
                fp=int(sum(pred & ~y)),
            )
    results["pi_fp32"] = {
        k: pi[k] for k in ("image_auroc", "pixel_auroc_128", "threshold")
    }
    results["images"] = len(rows)
    results["anomalies"] = int(sum(labels))
    results["normals"] = len(rows) - sum(labels)
    results["complete_test_set"] = complete
    results["decisions_matching_fp32"] = sum(
        int(r["decision"]) == r["fp32_decision"] for r in obs
    )
    results["decisions_matching_simulation"] = sum(
        int(r["decision"]) == (r["sim_score"] > protocol["threshold"]) for r in obs
    )
    results["patch_mae_vs_simulation"] = float(np.mean(errors))
    results["patch_max_abs_error_vs_simulation"] = map_max
    for k, scale in (
        ("inference_ms", 1),
        ("cnn_us", 0.001),
        ("head_us", 0.001),
        ("serial_roundtrip_ms", 1),
    ):
        values = np.array([float(r[k]) * scale for r in obs])
        results[k.removesuffix("_us").removesuffix("_ms") + "_ms"] = {
            f"p{p}": float(np.percentile(values, p)) for p in (50, 95)
        }
    results["free_psram_bytes_after_inference_min"] = min(
        int(r["free_psram_bytes"]) for r in obs
    )
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "board-maps.npz",
        images=np.array([r["image"] for r in obs]),
        maps=np.stack(board_maps),
    )
    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    with (args.out / "images.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=obs[0], lineterminator="\n")
        w.writeheader()
        w.writerows(obs)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "pi", "measured", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--subset", action="store_true", help="Audit selected images and omit test-set AUROC.")
    summarize(parser.parse_args())
