"""Export a 224 px four-shot bottle PatchCore detector for ESP32-S3."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.executor import TorchExecutor
from PIL import Image

from edgead.data import DEFAULT_QUANTILE, fewshot_split, load_image, test_samples
from edgead.models import Detector


class ResNetStages(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.stem, self.layer2, self.layer3 = net

    def forward(self, image):
        l2 = self.layer2(self.stem(image))
        return l2, self.layer3(l2)


def main(data, out, coreset_source="deployed", seed=11, bits=8):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model = Detector("patchcore", "resnet18", 224, coreset=0.10, seed=seed)
    backbone = model._backbone
    split = fewshot_split(data, "bottle", 4, seed)

    def input_tensor(path):
        image = load_image(path).resize((224, 224), Image.Resampling.BILINEAR)
        rgb = (
            torch.from_numpy(np.array(image, dtype=np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        return (rgb - backbone.mean) / backbone.std

    onnx = out / "resnet18.onnx"
    torch.onnx.export(
        ResNetStages(backbone.model).eval(),
        input_tensor(split.fit[0]),
        str(onnx),
        dynamo=False,
        input_names=["rgb"],
        output_names=["layer2", "layer3"],
        opset_version=13,
    )
    fit_inputs = [input_tensor(path) for path in split.fit]
    graph = espdl_quantize_onnx(
        str(onnx),
        str(out / "resnet18.espdl"),
        fit_inputs * 8,
        32,
        [1, 3, 224, 224],
        target="esp32s3",
        num_of_bits=bits,
        device="cpu",
        collate_fn=lambda x: x,
        error_report=False,
        export_test_values=False,
    )
    executor = TorchExecutor(graph=graph, device="cpu")

    def features(path):
        layers = executor.forward(input_tensor(path), output_names=["layer2", "layer3"])
        assert [tuple(layer.shape) for layer in layers] == [
            (1, 128, 28, 28),
            (1, 256, 14, 14),
        ]
        return backbone.pool_cnn_outputs(*layers)

    guides = None
    if coreset_source == "fp32":
        guides = [model.extract(load_image(p)) for p in split.fit]
    model.fit_features([features(p) for p in split.fit], coreset_guides=guides)

    def distances(path):
        patches = features(path)
        return model._nearest_distances(patches.values.detach().cpu().numpy()).reshape(
            patches.grid_shape
        )

    cal = [float(distances(p).max()) for p in split.calibration]
    threshold = float(np.quantile(cal, DEFAULT_QUANTILE, method="higher"))
    bank = model._reference.astype("<f4")
    assert bank.shape == (313, 256)
    with (out / "reference.bin").open("wb") as f:
        f.write(struct.pack("<4sIIf", b"PCB1", *bank.shape, threshold))
        f.write(bank.tobytes())
    test = test_samples(data, "bottle")
    maps = np.stack([distances(s.image) for s in test])
    np.save(out / "simulated-maps.npy", maps)
    meta = {
        "category": "bottle",
        "shots": 4,
        "seed": seed,
        "resolution": 224,
        "coreset": 0.1,
        "coreset_source": "fp32" if coreset_source == "fp32" else f"int{bits}",
        "backbone_bits": bits,
        "fit": [str(p.relative_to(data)) for p in split.fit],
        "calibration": [str(p.relative_to(data)) for p in split.calibration],
        "threshold": threshold,
        "calibration_scores": cal,
        "test": [str(s.image.relative_to(data)) for s in test],
    }
    (out / "protocol.json").write_text(json.dumps(meta, indent=2))
    print(
        "Fitted",
        bank.shape,
        "threshold",
        threshold,
        "test maps",
        maps.shape,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--coreset-source",
        choices=("deployed", "fp32"),
        default="deployed",
        help="Feature space for selecting positions. The deployed bank always uses quantized backbone outputs.",
    )
    parser.add_argument("--bits", type=int, choices=(8, 16), default=8)
    args = parser.parse_args()
    main(args.data, args.out, args.coreset_source, args.seed, args.bits)
