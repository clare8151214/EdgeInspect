"""Prepare serial payloads; only decode and resize the RGB images on the host."""

import argparse
import csv
from pathlib import Path
from PIL import Image
from edgead.data import load_image, test_samples


def prepare(root, out):
    out.mkdir(parents=True, exist_ok=True)
    samples = test_samples(root, "bottle")
    # Start with one example from each label for a quick independent hardware check.
    healthy = next(s for s in samples if s.label == 0)
    anomaly = next(s for s in samples if s.label == 1)
    order = [healthy, anomaly] + [s for s in samples if s not in (healthy, anomaly)]
    with (out / "manifest.csv").open("w", newline="") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(["id", "image", "label"])
        for i, s in enumerate(order):
            name = f"{i:03d}"
            (out / (name + ".rgb")).write_bytes(
                load_image(s.image)
                .resize((224, 224), Image.Resampling.BILINEAR)
                .tobytes()
            )
            w.writerow([name, s.image.relative_to(root).as_posix(), s.label])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.out)
