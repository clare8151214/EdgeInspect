"""Export six DINOv2 blocks and evaluate weight quantization and normal-only FFN pruning."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from edgead.benchmark import _fixed_grid
from edgead.data import fewshot_split, load_image, load_mask, test_samples
from edgead.metrics import PixelAUROC, image_auroc
from edgead.models import Detector, _fit_pca


def raw(x):
    return x.detach().contiguous().cpu().numpy().astype("<f4").tobytes()


class Linear:
    def __init__(self, w, b, bits):
        maximum = 2 ** (bits - 1) - 1
        self.scale = w.abs().amax(dim=1).clamp(min=1.0e-12) / maximum
        self.q = torch.floor(w / self.scale[:, None] + 0.5).clamp(-maximum, maximum)
        self.b = b
        q = self.q.to(torch.int8).cpu().numpy()
        if bits == 4:
            q = (q[:, ::2] + 8).astype("uint8") | (
                (q[:, 1::2] + 8).astype("uint8") << 4
            )
        self.blob = raw(self.scale) + raw(b) + q.tobytes()

    def __call__(self, x):
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-12) / 127
        q = torch.floor(x / scale + 0.5).clamp(-127, 127)
        return (q @ self.q.T) * scale * self.scale + self.b


def tensor(image):
    a = np.array(image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))
    x = torch.from_numpy(a).permute(2, 0, 1).float()[None] / 255
    return (
        x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


def kept_channels(net, inputs, width, compensate):
    # Rank channels by their RMS activation on fit normals times outgoing weight norm.
    total = [torch.zeros(1536) for _ in range(6)]
    sums = [torch.zeros(1536) for _ in range(6)]
    counts = [0] * 6

    def hook(i):
        def accumulate(module, args):
            x = args[0]
            total[i].add_(x.square().sum(dim=(0, 1)))
            sums[i].add_(x.sum(dim=(0, 1)))
            counts[i] += x.shape[0] * x.shape[1]

        return accumulate

    handles = [
        b.mlp.fc2.register_forward_pre_hook(hook(i))
        for i, b in enumerate(net.encoder.layer)
    ]
    try:
        for x in inputs:
            net(x)
    finally:
        for h in handles:
            h.remove()
    selected = []
    for i, block in enumerate(net.encoder.layer):
        weight = block.mlp.fc2.weight
        mean = sums[i] / counts[i]
        second = total[i] / counts[i]
        variance = (second - mean.square()).clamp(min=0) if compensate else second
        keep = (variance.sqrt() * weight.norm(dim=0)).topk(width).indices.sort().values
        # Approximate the deleted neurons' average contribution with an output bias.
        mean[keep] = 0
        bias = weight @ mean if compensate else torch.zeros(384)
        selected.append((keep, bias))
    return selected


def attention_fp32(q, k, v):
    return ((q @ k.transpose(1, 2)) * 0.125).softmax(dim=-1) @ v


class Compact:
    def __init__(self, net, keep):
        e = net.embeddings
        p = e.patch_embeddings.projection
        self.patch = Linear(p.weight.flatten(1), p.bias, 8)
        position = e.interpolate_pos_encoding(torch.zeros(1, 257, 384), 224, 224)
        self.positions = torch.cat(
            [position[:, :1] + e.cls_token, e.register_tokens, position[:, 1:]], dim=1
        )[0]
        self.blocks = []
        self.parts = [self.patch.blob + raw(self.positions), b""]
        for i, (layer, (idx, bias)) in enumerate(zip(net.encoder.layer, keep)):
            a = layer.attention.attention
            qkv = Linear(
                torch.cat([f.weight for f in (a.query, a.key, a.value)]),
                torch.cat([f.bias for f in (a.query, a.key, a.value)]),
                4,
            )
            proj = layer.attention.output.dense
            proj = Linear(proj.weight, proj.bias, 4)
            up = Linear(layer.mlp.fc1.weight[idx], layer.mlp.fc1.bias[idx], 4)
            down = Linear(layer.mlp.fc2.weight[:, idx], layer.mlp.fc2.bias + bias, 4)
            n1, n2 = layer.norm1, layer.norm2
            s1, s2 = layer.layer_scale1.lambda1, layer.layer_scale2.lambda1
            self.blocks.append((n1, qkv, proj, s1, n2, up, down, s2))
            self.parts[int(i >= 2)] += b"".join(
                [
                    raw(n1.weight),
                    raw(n1.bias),
                    qkv.blob,
                    proj.blob,
                    raw(s1),
                    raw(n2.weight),
                    raw(n2.bias),
                    up.blob,
                    down.blob,
                    raw(s2),
                ]
            )

    def __call__(self, x, attention=attention_fp32):
        patches = self.patch(F.unfold(x, kernel_size=14, stride=14)[0].T)
        h = self.positions.clone()
        h[5:] += patches
        features = []
        for i, (n1, qkv, proj, s1, n2, up, down, s2) in enumerate(self.blocks):
            q, k, v = qkv(n1(h)).view(-1, 3, 6, 64).permute(1, 2, 0, 3).unbind()
            att = attention(q, k, v)
            h = h + proj(att.transpose(0, 1).reshape(-1, 384)) * s1
            h = h + down(F.gelu(up(n2(h)))) * s2
            if i >= 2:
                features.append(h[5:])
        return torch.stack(features).mean(0)


def residual(x, mean, basis):
    y = x - mean
    return np.square(y - (y @ basis) @ basis.T).sum(1).reshape(16, 16)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=True)
    det = Detector("subspace", "dinov2_small_6block", 224, rank=64)
    net = det._backbone.model
    split = fewshot_split(args.data, "bottle", 4, 11)
    samples = test_samples(args.data, "bottle")
    paths = list(split.fit) + list(split.calibration) + [s.image for s in samples]
    images = [load_image(p) for p in paths]
    inputs = [tensor(im) for im in images]
    summary = {
        "fit": [str(p.relative_to(args.data)) for p in split.fit],
        "calibration": [str(p.relative_to(args.data)) for p in split.calibration],
        "test": [str(s.image.relative_to(args.data)) for s in samples],
    }
    for name, width in [
        ("fp32", 1536),
        ("w4", 1536),
        ("w4_ffn_half", 768),
        ("w4_ffn_75_centered", 1152),
    ]:
        if name == "fp32":

            def features(x):
                return torch.stack(
                    net(x, output_hidden_states=True).hidden_states[3:7]
                )[:, 0, 5:].mean(0)

            encoded = None
        else:
            idx = (
                [(torch.arange(1536), torch.zeros(384))] * 6
                if width == 1536
                else kept_channels(net, inputs[:4], width, name.endswith("centered"))
            )
            encoded = Compact(net, idx)
            features = encoded
        feats = [features(x).numpy() for x in inputs]
        mean, basis = _fit_pca(np.concatenate(feats[:4]), rank=64)

        maps = [residual(x, mean, basis) for x in feats[4:]]
        cal = [det._postprocess(m, im.size)[0] for m, im in zip(maps[:8], images[4:12])]
        threshold = float(np.quantile(cal, 0.95, method="higher"))
        labels = np.array([s.label for s in samples], dtype=bool)
        scores = []
        with PixelAUROC(args.out) as pix:
            for m, im, s in zip(maps[8:], images[12:], samples):
                score, heat = det._postprocess(m, im.size)
                scores.append(score)
                mask = load_mask(s.mask, im.size) if s.mask else None
                pix.add(*_fixed_grid(heat, mask, 128))
            pixel_auc = pix.compute()
        pred = np.array(scores) > threshold
        item = {
            "image_auc": image_auroc(labels, scores),
            "pixel_auc": pixel_auc,
            "tp": int(pred[labels].sum()),
            "fp": int(pred[~labels].sum()),
            "threshold": threshold,
        }
        if encoded is not None:
            front = (
                struct.pack("<4sIIf", b"DS61", width, len(encoded.parts[1]), threshold)
                + raw(torch.from_numpy(mean))
                + raw(torch.from_numpy(basis.T))
                + encoded.parts[0]
            )
            (args.out / (name + "_front.bin")).write_bytes(front)
            (args.out / (name + "_tail.bin")).write_bytes(encoded.parts[1])
            item["payload_bytes"] = len(front) + len(encoded.parts[1])
        summary[name] = item
        print(name, item, flush=True)
        np.savez_compressed(
            args.out / (name + "_test.npz"), maps=maps[8:], scores=scores
        )
        (args.out / "desktop.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
