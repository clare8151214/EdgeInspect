"""Compare raw and registered screw inputs with PCA and local patch matching on Pi."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from edgead.data import load_image
from experiments.pi_registration.screw import panels, unit, local_distance
from experiments.pi_robustness.features import model_hash
from experiments.pi_robustness.head import POST, fit
from experiments.transfer_fp32.run_small import make_model


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    model = make_model("cpu")
    sha = model_hash()
    raw_meta = json.loads((args.inputs / "screw.json").read_text())
    packed = args.inputs / "screw.npz"
    if (
        sha != raw_meta["model_sha256"]
        or hashlib.sha256(packed.read_bytes()).hexdigest() != raw_meta["inputs_sha256"]
    ):
        raise ValueError("Original Pi backbone or input mismatch")
    raw = dict(zip(raw_meta["ids"], np.load(args.inputs / "screw.npy", mmap_mode="r"), strict=True))
    with np.load(packed, allow_pickle=False) as z:
        checks = json.loads(str(z["source"]))
        splits = json.loads(str(z["splits"]))
    if splits != raw_meta["splits"]:
        raise ValueError("Changed split")
    tests = sorted(k for k in checks if k.startswith("test/"))
    folded, geometry, elapsed = {}, {}, []
    for i, key in enumerate(sorted(checks)):
        if i % 40 == 0:
            print("features", i, len(checks), flush=True)
        path = args.data / "screw" / key
        if hashlib.sha256(path.read_bytes()).hexdigest() != checks[key]:
            raise ValueError(f"Source mismatch: {path}")
        image = load_image(path)
        start = perf_counter()
        tile, transform = panels(image)
        elapsed.append((perf_counter() - start) * 1000)
        folded[key] = model.extract(tile).values
        geometry[key] = transform.tolist()
    rows, maps = [], []
    for layout, lookup in (("raw", raw), ("folded", folded)):
        for seed, split in splits.items():
            pca = fit(lookup, split, "screw", "baseline", int(seed), sha)
            pca.save(args.out / f"{layout}-{seed}.npz")
            bank = unit(np.stack([lookup[k] for k in split["fit"]]))
            np.save(args.out / f"{layout}-{seed}-bank.npy", bank)

            def local(key):
                m = local_distance(lookup[key], bank, layout == "folded")
                return POST._postprocess(m, (224, 224))[0], m

            cutoff = max(local(k)[0] for k in split["calibration"])
            for key in tests:
                for name, ref in (("pca", pca.threshold), ("local", cutoff)):
                    score, residual = pca.predict(lookup[key]) if name == "pca" else local(key)
                    rows.append(
                        dict(
                            image=key,
                            layout=layout,
                            method=name,
                            seed=seed,
                            threshold=ref,
                            score=score,
                            anomaly=int(score > ref),
                        )
                    )
                    maps.append(residual)
            print(layout, seed, "complete", flush=True)
    np.savez_compressed(args.out / "patches.npz", maps=maps)
    with (args.out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(
        model_sha256=sha,
        inputs_sha256=raw_meta["inputs_sha256"],
        splits=splits,
        panels_ms_p50=float(np.median(elapsed)),
        panels_ms_p95=float(np.percentile(elapsed, 95)),
        reference_pca_bytes=pca.mean.nbytes + pca.basis.nbytes,
        reference_local_bytes=bank.nbytes,
    )
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (args.out / "geometry.json").write_text(json.dumps(geometry) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "inputs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
