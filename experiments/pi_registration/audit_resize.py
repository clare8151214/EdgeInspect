"""Check native Pi PNG preprocessing against paired RGB inputs and juice decisions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version

from edgead.data import load_image
from experiments.pi_registration.inspect_juice import read, write
from experiments.pi_registration.juice import JuiceReference, describe


def run(args):
    with np.load(args.input, allow_pickle=False) as data:
        sources = json.loads(str(data["source"]))
        images = dict(zip(data["ids"].tolist(), data["images"], strict=True))
    scores = {
        (r["seed"], r["image"]): float(r["logic"]) * float(r["logic_threshold"])
        for r in read(args.results / "scores.csv")
        if r["normal_examples"] == "16"
    }
    refs = {
        seed: JuiceReference.load(args.profiles / f"juice/logic-16-{seed}-cal64.npz")
        for seed in ("11", "22", "33")
    }
    keys = sorted(k for k in images if k.startswith(("test/", "validation/")))
    if not keys or set(scores) != {(s, k) for k in keys for s in refs}:
        raise ValueError("Expected complete 16-shot paired scores")
    rows = []
    for k in keys:
        path = args.loco / "juice_bottle" / k
        if hashlib.sha256(path.read_bytes()).hexdigest() != sources[k]:
            raise ValueError(f"Changed source: {k}")
        rgb = np.asarray(load_image(path).resize((224, 224), Image.Resampling.BICUBIC))
        delta = np.abs(rgb.astype(np.int16) - images[k])
        obs = describe(rgb)
        for seed, ref in refs.items():
            value = ref.predict(obs)[0]
            paired = scores[seed, k]
            rows.append(
                dict(
                    image=k,
                    seed=seed,
                    pillow=pillow_version,
                    channels_changed=int(np.count_nonzero(delta)),
                    max_delta=int(delta.max()),
                    paired=paired,
                    native=value,
                    threshold=ref.threshold,
                    decision_changed=int((value > ref.threshold) != (paired > ref.threshold)),
                )
            )
    write(args.results / "resize.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "loco", "profiles", "results"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
