"""Build a single RQ3 profile using only the specified raw normal images."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from edgead.data import DEFAULT_SHOTS, load_image
from experiments.pi_robustness.features import model_hash
from experiments.rq3.bank import allocate, allocate_tiles, foreground
from experiments.rq3.cache import prepare
from experiments.rq3.calibration import limits
from experiments.rq3.shots import configs, save_calibrated, score
from experiments.transfer_fp32.run_small import make_model


def validate(args):
    shots = len(args.fit)
    if shots not in DEFAULT_SHOTS or len(args.normals) not in (8, 64):
        raise ValueError("Use 1, 2 or 4 fit images plus 8 or 64 calibration normals")
    if (args.layout, args.policy, args.percent) not in configs(shots):
        raise ValueError("Unsupported layout, policy or budget")
    paths = args.fit + args.normals
    if len({sha256(p.read_bytes()).digest() for p in paths}) != len(paths):
        raise ValueError("Duplicate fit or calibration image")
    if args.out.suffix != ".npz" or args.out.exists():
        raise ValueError("Specify a new .npz path")


@torch.inference_mode()
def fit(args):
    validate(args)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = make_model("cpu")

    def tile(path):
        return prepare(load_image(path), args.category)[0]

    tiles = [tile(p) for p in args.fit]
    active = foreground(tiles) if args.foreground else np.ones((16, 16), bool)
    features = np.stack([model.extract(image).values for image in tiles])
    bank = (
        allocate(features, args.policy, 2)
        if args.layout == "cell"
        else allocate_tiles(features, args.policy, args.percent)
    )
    maps = np.stack(
        [
            bank.distance(model.extract(tile(p)).values, args.category == "screw")
            for p in args.normals
        ]
    )
    cuts = limits(*score(maps, active))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save_calibrated(
        args.out,
        bank,
        active,
        cuts,
        args.category,
        model_hash(),
        len(tiles),
        args.layout,
        args.policy,
        args.percent,
    )
    print(args.out, len(bank.vectors), "vectors", ", ".join(cuts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--category", choices=("screw", "capsule"), required=True)
    p.add_argument("--fit", type=Path, nargs="+", required=True)
    p.add_argument("--normals", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layout", choices=("tile", "cell"), default="tile")
    p.add_argument("--policy", choices=("uniform", "adaptive", "full"), default="adaptive")
    p.add_argument("--percent", type=int, choices=(50, 75, 100), default=50)
    p.add_argument("--foreground", action="store_true")
    fit(p.parse_args())
