#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Convert the pinned decoded-model oracle to the BFD1 diagnostic stream."""

from __future__ import annotations

import argparse
import hashlib
import struct
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "reference/weights.txt"
WEIGHTS_SHA256 = "352d79d3ee5a6ffed1f0fcf26acc8c31663b269d7e0b7a6d19ec842640785d66"
TENSORS = (
    ("wte", 864, 1_184),
    ("wpe", 256, 2_912),
    ("lm_head", 864, 3_424),
    ("layers.0.attn_wq", 1_024, 5_152),
    ("layers.0.attn_wk", 1_024, 7_200),
    ("layers.0.attn_wv", 1_024, 9_248),
    ("layers.0.attn_wo", 1_024, 11_296),
    ("layers.0.mlp_fc1", 4_096, 13_344),
    ("layers.0.mlp_fc2", 4_096, 21_536),
    ("tokenizer.uchars", 26, 29_728),
    ("rng.state", 1, 29_936),
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def header() -> bytes:
    result = bytearray(b"BFD1")
    for ordinal, (_, count, offset) in enumerate(TENSORS):
        result.extend(struct.pack("<BII", ordinal, count, offset))
    return bytes(result)


def convert() -> tuple[bytes, int]:
    raw = WEIGHTS.read_bytes()
    if sha256(raw) != WEIGHTS_SHA256:
        raise ValueError("reference/weights.txt SHA-256 mismatch")

    weights = bytearray()
    tokenizer = bytearray()
    rng_state: int | None = None
    groups: list[str] = []
    counts: Counter[str] = Counter()
    configs: dict[str, int] = {}

    for line_number, line in enumerate(raw.decode("ascii").splitlines(), 1):
        fields = line.split()
        if fields[0] == "W" and len(fields) == 5:
            name = fields[1]
            value = int(fields[4], 10)
            if value < -(1 << 63) or value >= 1 << 63:
                raise ValueError(f"weight outside int64 on line {line_number}")
            if value % (1 << 36):
                raise ValueError(f"weight is not on the F12 grid on line {line_number}")
            if not groups or groups[-1] != name:
                if name in groups:
                    raise ValueError(f"non-contiguous tensor {name!r}")
                groups.append(name)
            counts[name] += 1
            weights.extend(struct.pack("<q", value))
        elif fields[0] == "U" and len(fields) == 3:
            index, value = map(int, fields[1:])
            if index != len(tokenizer) or not 0 <= value <= 255:
                raise ValueError(f"invalid tokenizer entry on line {line_number}")
            tokenizer.append(value)
        elif fields[0] == "RSTATE" and len(fields) == 2:
            if rng_state is not None:
                raise ValueError("duplicate RNG state")
            rng_state = int(fields[1], 10)
            if not 0 <= rng_state < 1 << 64:
                raise ValueError("RNG state outside uint64")
        elif fields[0] == "CFG" and len(fields) == 3:
            configs[fields[1]] = int(fields[2], 10)
        else:
            raise ValueError(f"unsupported weights line {line_number}: {line!r}")

    expected_weight_tensors = TENSORS[:9]
    if groups != [entry[0] for entry in expected_weight_tensors]:
        raise ValueError(f"weight tensor order mismatch: {groups!r}")
    for name, count, _ in expected_weight_tensors:
        if counts[name] != count:
            raise ValueError(f"weight count mismatch for {name}: {counts[name]}")
    if len(tokenizer) != 26 or rng_state is None:
        raise ValueError("decoded metadata is incomplete")
    if configs != {"vocab_size": 27, "bos": 26}:
        raise ValueError(f"decoded config mismatch: {configs!r}")

    weight_count = sum(counts.values())
    result = header() + weights + tokenizer + struct.pack("<Q", rng_state)
    expected_size = len(header()) + weight_count * 8 + 26 + 8
    if len(result) != expected_size:
        raise AssertionError("BFD1 output length mismatch")
    return result, weight_count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    expected, weight_count = convert()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    expected_path = arguments.output_dir / "expected.bin"
    expected_path.write_bytes(expected)
    manifest = (
        "format=BFD1\n"
        f"source=reference/weights.txt\n"
        f"source_sha256={WEIGHTS_SHA256}\n"
        f"weight_values={weight_count}\n"
        "tokenizer_values=26\n"
        "rng_values=1\n"
        f"expected_bytes={len(expected)}\n"
        f"expected_sha256={sha256(expected)}\n"
    )
    (arguments.output_dir / "manifest.txt").write_text(manifest, encoding="ascii")
    print(manifest, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
