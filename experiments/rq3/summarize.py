"""Summarize E7 across seeds and render the learned spatial budgets as an SVG."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median

from experiments.rq3.bank import CONFIGS


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(root):
    summary = []
    for mode in ("all", "foreground"):
        for cat in ("screw", "capsule"):
            run = root / mode / cat
            metrics = read(run / "metrics.csv")
            for name, k in CONFIGS:
                rows = [r for r in metrics if r["policy"] == name and int(r["vectors"]) == k * 256]
                if sorted(r["seed"] for r in rows) != ["11", "22", "33"]:
                    raise ValueError("Missing seed")

                def avg(key, denom=None):
                    return mean(float(r[key]) / (float(r[denom]) if denom else 1) for r in rows)

                record = dict(
                    mode=mode,
                    category=cat,
                    policy=name,
                    vectors=k * 256,
                    bank_bytes=int(avg("bank_bytes")),
                    small_auc=avg("small_auc"),
                    all_auc=avg("all_auc"),
                    small_pixel_auc=avg("small_pixel_auc"),
                    small_hit_rate=avg("small_peak_hits", "small"),
                    recall8=avg("small_tp8", "small"),
                    fpr8=avg("fp8", "normals"),
                    recall64=avg("small_tp64", "small"),
                    fpr64=avg("fp64", "normals"),
                    roc_recall=avg("small_tp_fpr05", "small"),
                    roc_fpr=avg("fp_fpr05", "normals"),
                    scoring_p50_ms=median(float(r["score_ms_p50"]) for r in rows),
                )
                summary.append(record)
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


def plot(root):
    # Each square is one patch, not a pixel or a defect annotation.
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 435" width="900" height="435" font-family="sans-serif" fill="#142d40">',
        "<title>Normal reference vectors per patch, 4-shot, seed 11</title>",
        '<rect width="900" height="435" fill="white"/>',
        '<text x="32" y="38" font-size="22" font-weight="bold">Where do the 512 reference vectors go?</text>',
        '<text x="32" y="65" font-size="15">4 normal images · seed 11 · 16 × 16 patches · no defect labels</text>',
    ]
    colors = ["#e2ecf1", "#91cdca", "#308e8b", "#0a4057"]
    for i, (title, cat, policy) in enumerate(
        [
            ("Uniform · both products", "screw", "uniform"),
            ("Adaptive · screw", "screw", "adaptive"),
            ("Adaptive · capsule", "capsule", "adaptive"),
        ]
    ):
        x = 32 + i * 294
        (r,) = [
            r
            for r in read(root / "all" / cat / "allocation.csv")
            if r["seed"] == "11" and r["policy"] == policy and r["vectors"] == "512"
        ]
        counts = list(map(int, r["counts"]))
        if len(counts) != 256 or sum(counts) != 512:
            raise ValueError("Unexpected allocation")
        svg.append(f'<text x="{x}" y="103" font-size="17" font-weight="bold">{title}</text>')
        for j, n in enumerate(counts):
            svg.append(
                f'<rect x="{x + 16 * (j % 16)}" y="{120 + 16 * (j // 16)}" width="15" height="15" fill="{colors[n - 1]}"/>'
            )
        if i == 1:
            svg.append(f'<path d="M{x},247.5 h256" stroke="#e76f22" stroke-width="2"/>')
    for i, color in enumerate(colors):
        x = 32 + i * 62
        svg.append(
            f'<rect x="{x}" y="399" width="16" height="16" fill="{color}"/><text x="{x + 22}" y="413">{i + 1}</text>'
        )
    svg.append(
        '<text x="281" y="413" font-size="15">Vectors per patch. Orange line separates the two screw panels.</text></svg>'
    )
    (root / "allocation.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    folder = parser.parse_args().root
    summarize(folder)
    plot(folder)
