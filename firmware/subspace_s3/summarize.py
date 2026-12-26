"""Compare CRC-verified board maps with the desktop results on the identical image IDs."""

import argparse
import csv
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from edgead.benchmark import _fixed_grid
from edgead.data import load_mask, test_samples
from edgead.metrics import PixelAUROC, image_auroc
from edgead.models import Detector
from firmware.subspace_s3.serial_eval import input_rgb


def summarize(args):
    args.out.mkdir(parents=True, exist_ok=True)
    report = json.loads((args.model / "desktop.json").read_text())
    samples = test_samples(args.data, "bottle")
    ids = [str(s.image.relative_to(args.data)) for s in samples]
    if ids != report["test"]:
        raise ValueError("Desktop evaluation and dataset file lists differ")
    sim = np.load(args.model / "w4_test.npz")
    rows, maps = [], []
    mode = None
    # The postprocessor uses just these two dataset-independent settings.
    post = Detector("subspace", "demo", 224)
    with PixelAUROC(args.out) as pix:
        for i, s in enumerate(samples):
            name = s.image.parent.name + "_" + s.image.stem
            f = args.measured / (name + ".json")
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            # Early firmware had FP32 attention and no mode field.
            r.setdefault("attention", "fp32")
            r.setdefault("input_gain", 1.0)
            if rows and r["input_gain"] != rows[0]["input_gain"]:
                raise ValueError("Mixed input gains in measurement folder")
            if "input_crc32" in r:
                rgb = input_rgb(s.image, r["input_gain"])
                if int(r["input_crc32"], 16) != zlib.crc32(rgb):
                    raise ValueError(f"Input image does not match the measured dataset: {s.image}")
            if mode is None:
                mode = r["attention"]
            elif mode != r["attention"]:
                raise ValueError("Mixed attention modes in measurement folder")
            if rows and ("attention_us" in r) != ("attention_us" in rows[0]):
                raise ValueError("Use the same --profile setting for every image")
            data = f.with_suffix(".f32").read_bytes()
            if r["image"] != s.image.parent.name + "/" + s.image.name or zlib.crc32(
                data
            ) != int(r["map_crc32"], 16):
                raise ValueError(f"Map identity or CRC differs for {name}")
            m = np.frombuffer(data, dtype="<f4").reshape(16, 16)
            if not np.isfinite(m).all() or (m < 0).any():
                raise ValueError(f"Invalid map for {name}")
            with Image.open(s.image) as im:
                score, heat = post._postprocess(m, im.size)
                mask = load_mask(s.mask, im.size) if s.mask else None
            if not np.isclose(r["score"], score, atol=1e-4) or not np.isclose(
                r["threshold"], report["w4"]["threshold"]
            ):
                raise ValueError(
                    f"Board aggregation or detector threshold differs for {name}"
                )
            pix.add(*_fixed_grid(heat, mask, 128))
            maps.append(m)
            diff = np.abs(sim["maps"][i] - m)
            sim_score = float(sim["scores"][i])
            rows.append(
                dict(
                    **r,
                    label=s.label,
                    simulation_score=sim_score,
                    decision_matches=(r["anomaly"] == (sim_score > r["threshold"])),
                    patch_mae=float(diff.mean()),
                    patch_max_abs=float(diff.max()),
                    inference_s=(r["embedding_us"] + r["blocks_us"] + r["head_us"])
                    / 1e6,
                )
            )
        if not rows:
            raise ValueError("No complete device measurements")
        board = {
            "images": len(rows),
            "attention": mode,
            "input_gain": rows[0]["input_gain"],
            "simulation_reference": "w4_test.npz (FP32 attention)",
            "image_auc": None,
            "pixel_auc": None,
        }
        if len(rows) == len(samples):
            board["image_auc"] = image_auroc(
                [r["label"] for r in rows], [r["score"] for r in rows]
            )
            board["pixel_auc"] = pix.compute()
    board.update(
        tp=sum(r["anomaly"] and r["label"] for r in rows),
        fp=sum(r["anomaly"] and not r["label"] for r in rows),
        anomalies=sum(r["label"] for r in rows),
        matching_decisions=sum(r["decision_matches"] for r in rows),
        worst_patch_abs=max(r["patch_max_abs"] for r in rows),
        min_sampled_free_psram=min(r["free_psram_bytes"] for r in rows),
    )
    for key in ("inference_s", "roundtrip_s", "embedding_us", "blocks_us", "head_us"):
        board[key + "_p50"] = float(np.median([r[key] for r in rows]))
    for key in ("inference_s", "roundtrip_s"):
        times = [r[key] for r in rows]
        board[key + "_p95"] = float(np.quantile(times, 0.95))
        board[key + "_max"] = max(times)
    board["false_positives"] = [
        r["image"] for r in rows if r["anomaly"] and not r["label"]
    ]
    board["false_negatives"] = [
        r["image"] for r in rows if not r["anomaly"] and r["label"]
    ]
    if "attention_us" in rows[0]:
        for key in ("qkv_us", "attention_us", "project_us", "up_us", "down_us"):
            board[key + "_p50"] = float(np.median([r[key] for r in rows]))
    report["device_w4"] = board
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.out / "images.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        args.out / "board-maps.npz", images=[r["image"] for r in rows], maps=maps
    )
    print(json.dumps(board, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "model", "measured", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    summarize(parser.parse_args())
