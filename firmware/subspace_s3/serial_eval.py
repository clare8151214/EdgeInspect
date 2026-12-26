"""Run named images on the board, verify the returned data, and save raw 16x16 maps."""

import argparse
import json
import math
import struct
import time
import zlib
from pathlib import Path

from PIL import Image

COMMANDS = {
    "fp32": "INFER",
    "qk": "INFER_QK",
    "int8": "INFER_INT8",
    "res": "INFER_RES",
}
PROFILE_FIELDS = ("qkv_us", "attention_us", "project_us", "up_us", "down_us")


def wait_for(port, prefix, seconds):
    end = time.monotonic() + seconds
    recent = bytearray()
    pending = bytearray()
    while time.monotonic() < end:
        # A read timeout may split even the first byte of a valid reply.
        # Keep partial lines, but bound boot ROM traffic without a newline.
        chunk = port.read_until(size=256)
        if not chunk:
            continue
        pending.extend(chunk)
        del pending[:-256]
        if not pending.endswith(b"\n"):
            continue
        line = bytes(pending)
        pending.clear()
        if line.startswith(prefix):
            return line.decode("ascii").strip()
        if line.startswith(b"SERR"):
            raise RuntimeError(line.decode("ascii", "replace"))
        recent.extend(line)
        del recent[:-1000]
    raise TimeoutError(f"Waiting for {prefix!r}, received {bytes(recent)!r}")


def input_rgb(image, gain=1.0):
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("Input gain must be finite and positive")
    with Image.open(image) as im:
        rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    if gain != 1.0:
        lut = [min(255, round(level * gain)) for level in range(256)]
        rgb = rgb.point(lut * 3)
    return rgb.tobytes()


def infer(port, image, attention="fp32", gain=1.0):
    rgb = input_rgb(image, gain)
    checksum_in = f"{zlib.crc32(rgb):08x}"
    start = time.monotonic()
    port.write(f"{COMMANDS[attention]} {len(rgb)} {checksum_in}\n".encode())
    wait_for(port, b"SDATA", 5)
    port.write(rgb)
    line = wait_for(port, b"SRESULT", 240)
    _, score, threshold, decision, embedding, blocks, head, free, checksum = (
        line.split()
    )
    data = port.read(16 * 16 * 4)
    elapsed = time.monotonic() - start
    if len(data) != 1024 or zlib.crc32(data) != int(checksum, 16):
        raise ValueError("Incomplete/corrupt patch map")
    values = struct.unpack("<256f", data)
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("Invalid residual")
    if not math.isfinite(float(score)) or not math.isfinite(float(threshold)):
        raise ValueError("Invalid score")
    if int(decision) != (float(score) > float(threshold)):
        raise ValueError("Inconsistent board decision")
    return {
        "attention": attention,
        "input_gain": gain,
        "input_crc32": checksum_in,
        "score": float(score),
        "threshold": float(threshold),
        "anomaly": bool(int(decision)),
        "embedding_us": int(embedding),
        "blocks_us": int(blocks),
        "head_us": int(head),
        "free_psram_bytes": int(free),
        "roundtrip_s": elapsed,
        "map_crc32": checksum,
    }, data


def main(args):
    import serial

    args.out.mkdir(parents=True, exist_ok=True)
    port = serial.Serial(port=None, baudrate=921600, timeout=0.5, write_timeout=15)
    port.dtr = port.rts = False
    port.port = args.port
    with port:
        for _ in range(12):
            # A blank line is rejected by the command parser. Wait for that
            # reply so a boot-time READY banner cannot satisfy our PING.
            port.reset_input_buffer()
            port.write(b"\n")
            try:
                wait_for(port, b"SERR command", 2)
                port.write(b"PING\n")
                wait_for(port, b"SREADY", 2)
                break
            except TimeoutError:
                continue
        else:
            raise RuntimeError("No SubspaceAD handshake")
        images = args.image
        if args.test_dir:
            images = sorted(args.test_dir.glob("*/*.png"))
            if not images:
                raise ValueError(f"No class/filename.png inputs in {args.test_dir}")
        keys = [(p.parent.name, p.stem) for p in images]
        if len(set(keys)) != len(keys):
            raise ValueError("Repeated class/filename. Use one dataset per run.")
        for image in images:
            name = image.parent.name + "_" + image.stem
            row, data = infer(port, image, args.attention, args.input_gain)
            if args.profile:
                port.write(b"PROFILE\n")
                fields = wait_for(port, b"SPROFILE ", 2).split()[1:]
                if len(fields) != len(PROFILE_FIELDS):
                    raise ValueError("Malformed stage profile")
                times = [int(field) for field in fields]
                if min(times) <= 0 or sum(times) > row["blocks_us"]:
                    raise ValueError("Inconsistent stage timings")
                row.update(zip(PROFILE_FIELDS, times))
            (args.out / (name + ".f32")).write_bytes(data)
            row["image"] = image.parent.name + "/" + image.name
            result = args.out / (name + ".json")
            temporary = result.with_suffix(".tmp")
            temporary.write_text(json.dumps(row))
            temporary.replace(result)
            print(
                row["image"],
                row["score"],
                row["anomaly"],
                round(row["roundtrip_s"], 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", required=True)
    p.add_argument("--attention", choices=COMMANDS, default="fp32")
    p.add_argument("--input-gain", type=float, default=1.0, help="RGB multiplier after resizing")
    p.add_argument("--profile", action="store_true", help="Save Transformer stage timings")
    p.add_argument("--out", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=Path, action="append")
    g.add_argument("--test-dir", "--bottle-test", type=Path)
    main(p.parse_args())
