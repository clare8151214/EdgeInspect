"""Send prepared RGB images to the ESP32-S3, verify each response and save its raw patch map."""

import argparse
import csv
from contextlib import contextmanager
import math
from pathlib import Path
import struct
from time import monotonic
import zlib

import serial


def wait_line(port, expected, seconds):
    deadline = monotonic() + seconds
    recent = bytearray()
    while monotonic() < deadline:
        line = port.readline()
        if line.startswith(expected):
            return line.decode("ascii").strip()
        if line.startswith(b"PCERR"):
            raise RuntimeError(line.decode("ascii", "replace"))
        recent.extend(line)
        del recent[:-512]
    raise TimeoutError(f"Timed out waiting for {expected!r}. Last bytes: {recent!r}")


@contextmanager
def connect(name):
    port = serial.Serial(port=None, baudrate=921600, timeout=0.4, write_timeout=12)
    port.dtr = False
    port.rts = False
    port.port = name
    with port:
        for _ in range(12):
            port.write(b"PING\n")
            try:
                wait_line(port, b"PCREADY ", 2)
                break
            except TimeoutError:
                continue
        else:
            raise RuntimeError("No PatchCore firmware handshake")

        yield port


def infer(port, payload):
    start = monotonic()
    port.write(f"INFER {len(payload)} {zlib.crc32(payload):08x}\n".encode())
    wait_line(port, b"PCDATA", 5)
    port.write(payload)
    response = wait_line(port, b"PCRESULT ", 120).split()
    _, score, threshold, decision, pre, cnn, head, free, crc = response
    data = port.read(28 * 28 * 4)
    elapsed = monotonic() - start
    if len(data) != 28 * 28 * 4 or zlib.crc32(data) != int(crc, 16):
        raise ValueError("Corrupt patch map")
    values = struct.unpack("<784f", data)
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("Invalid patch distances")
    if not math.isclose(float(score), max(values), rel_tol=1e-6) or int(
        decision
    ) != int(float(score) > float(threshold)):
        raise ValueError("Inconsistent score/decision")
    row = dict(
        score=score,
        threshold=threshold,
        decision=decision,
        pre_us=pre,
        cnn_us=cnn,
        head_us=head,
        free_psram_bytes=free,
        serial_roundtrip_ms=round(elapsed * 1000, 3),
    )
    return row, data


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.image:
        from PIL import Image

        with Image.open(args.image) as source:
            rgb = source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        with connect(args.port) as port:
            result, data = infer(port, rgb.tobytes())
        stem = args.image.stem
        heatmap = Image.new("F", (28, 28))
        heatmap.putdata(struct.unpack("<784f", data))
        heatmap.save(args.out / (stem + "-patch-scores.tiff"))
        print(
            f"{'FAIL' if int(result['decision']) else 'PASS'}  score={result['score']}  threshold={result['threshold']}"
        )
        return

    with (args.inputs / "manifest.csv").open(newline="") as file:
        jobs = list(csv.DictReader(file))[args.start : args.stop]
    with connect(args.port) as port:
        for job in jobs:
            name = job["id"]
            result = args.out / (name + ".csv")
            if result.exists():
                with result.open(newline="") as file:
                    saved = list(csv.DictReader(file))
                if (
                    len(saved) != 1
                    or any(saved[0].get(k) != v for k, v in job.items())
                    or (args.out / (name + ".f32")).stat().st_size != 28 * 28 * 4
                ):
                    raise ValueError(f"Existing output does not match {name}")
                continue
            payload = (args.inputs / (name + ".rgb")).read_bytes()
            fields, data = infer(port, payload)
            row = {**job, **fields}
            (args.out / (name + ".f32")).write_bytes(data)
            with result.with_suffix(".tmp").open("w", newline="") as file:
                w = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                w.writeheader()
                w.writerow(row)
            result.with_suffix(".tmp").replace(result)
            print(
                f"{name}: score={row['score']} decision={row['decision']}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path)
    source.add_argument("--image", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    main(parser.parse_args())
