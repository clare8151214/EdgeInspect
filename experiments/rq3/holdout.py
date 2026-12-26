"""Additional Pi normals excluded from every RQ3 fit and calibration split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import PIL
import torch

from edgead.data import load_image
from experiments.pi_robustness.features import model_hash
from experiments.rq3.cache import prepare, splits
from experiments.transfer_fp32.run_small import make_model


def unused(base, groups):
    used = {k for split in groups.values() for k in split["fit"] + split["calibration"]}
    files = sorted(p.relative_to(base).as_posix() for p in base.glob("train/good/*.png"))
    if not used.issubset(files) or len(files) <= len(used):
        raise ValueError("Missing normal files or no independent holdout")
    return [k for k in files if k not in used]


@torch.inference_mode()
def run(data, cache, out):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = make_model("cpu")
    out.mkdir(parents=True, exist_ok=True)
    for category in ("screw", "capsule"):
        base = data / category
        meta = json.loads((cache / f"{category}.json").read_text())
        if (
            meta["splits"] != splits(data, category)
            or meta["model_sha256"] != model_hash()
            or meta["pillow"] != PIL.__version__
            or meta["torch"] != torch.__version__
        ):
            raise ValueError("Changed split, model or preprocessing environment")
        keys = unused(base, meta["splits"])
        if set(keys).intersection(meta["ids"]):
            raise ValueError("Holdout overlap")
        path = out / f"{category}.npy"
        if path.exists():
            raise FileExistsError(path)
        arr = np.lib.format.open_memmap(path, "w+", dtype=np.float32, shape=(len(keys), 256, 384))
        digests = {}
        for i, key in enumerate(keys):
            src = base / key
            digests[key] = sha256(src.read_bytes()).hexdigest()
            tile, _ = prepare(load_image(src), category)
            arr[i] = model.extract(tile).values
            if not np.isfinite(arr[i]).all():
                raise ValueError(key)
            if i % 40 == 0:
                print(category, i, len(keys), flush=True)
        arr.flush()
        del arr
        info = dict(category=category, model_sha256=meta["model_sha256"], ids=keys, sha256=digests)
        path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        print(category, "done", len(keys), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cache", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    run(a.data, a.cache, a.out)
