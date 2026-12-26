"""Extract one frozen Pi feature grid per unique image, without using masks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import PIL
from PIL import Image
import torch

from edgead.data import DEFAULT_SEEDS, fewshot_split, load_image
from experiments.pi_registration.screw import panels
from experiments.pi_robustness.features import model_hash
from experiments.transfer_fp32.run_small import make_model


def prepare(image, category):
    if category == "screw":
        tile, transform = panels(image)
        return tile, transform.tolist()
    if category == "capsule":
        return image.resize((224, 224), Image.Resampling.BICUBIC), None
    raise ValueError(category)


def splits(root, category):
    # Keep the original 8 calibration images, then append 56 from the
    # remaining training normals in the same seeded permutation.
    groups = {}
    for s in DEFAULT_SEEDS:
        split = fewshot_split(root, category, 60, s)

        def key(path):
            return path.relative_to(root / category).as_posix()

        fit = list(map(key, split.fit[:4]))
        cal = list(map(key, split.calibration + split.fit[4:]))
        if len(set(fit + cal)) != 68:
            raise ValueError("Expected 4 + 64 disjoint training normals")
        groups[str(s)] = {"fit": fit, "calibration": cal}
    return groups


@torch.inference_mode()
def run(data, out, categories):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = make_model("cpu")
    out.mkdir(exist_ok=True, parents=True)
    for category in categories:
        base = data / category
        groups = splits(data, category)
        names = {k for g in groups.values() for k in g["fit"] + g["calibration"]}
        tests = sorted(p.relative_to(base).as_posix() for p in (base / "test").glob("*/*.png"))
        ids = sorted(names) + tests
        if not tests or len(ids) != len(set(ids)):
            raise ValueError("Invalid test list")
        path = out / (category + ".npy")
        if path.exists() or path.with_suffix(".json").exists():
            raise FileExistsError(path)
        arr = np.lib.format.open_memmap(path, "w+", dtype=np.float32, shape=(len(ids), 256, 384))
        geometry, digests, elapsed = {}, {}, []
        for i, k in enumerate(ids):
            if i % 40 == 0:
                print(category, i, len(ids), flush=True)
            digests[k] = sha256((base / k).read_bytes()).hexdigest()
            tile, matrix = prepare(load_image(base / k), category)
            if matrix is not None:
                geometry[k] = matrix
            start = perf_counter()
            arr[i] = model.extract(tile).values
            elapsed.append((perf_counter() - start) * 1000)
            if not np.isfinite(arr[i]).all():
                raise ValueError(k)
        arr.flush()
        del arr
        meta = dict(
            category=category,
            model_sha256=model_hash(),
            splits=groups,
            ids=ids,
            sha256=digests,
            geometry=geometry,
            arch=platform.machine(),
            pillow=PIL.__version__,
            torch=torch.__version__,
            extract_p50_ms=float(np.median(elapsed)),
        )
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(category, "complete", meta["extract_p50_ms"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--categories", choices=("screw", "capsule"), nargs="+", default=["screw", "capsule"]
    )
    a = p.parse_args()
    run(a.data, a.out, a.categories)
