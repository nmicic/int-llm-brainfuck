#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Convert reference vectors into the compact BF primitive protocol."""

from __future__ import annotations

import argparse
import hashlib
import random
import struct
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VECTORS = ROOT / "reference/vectors.txt"
VECTORS_SHA256 = "52777e6d677dbb134164c25e6a4b1ece607b60d614cace51adac241c2d57f028"
MASK64 = (1 << 64) - 1
OUTPUT_SIZES = {
    1: 8, 2: 8, 3: 8, 4: 1, 5: 1, 6: 1, 7: 8, 8: 8,
    9: 8, 10: 1, 11: 8, 12: 8, 13: 16, 14: 8, 15: 8,
    16: 8, 17: 8, 18: 8, 19: 8, 20: 16, 21: 21, 22: 16, 23: 8,
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def signed(value: str) -> int:
    return int(value, 10)


def protocol_record(operation: int, left: int = 0, right: int = 0) -> bytes:
    return bytes((operation,)) + struct.pack(
        "<QQ", left & MASK64, right & MASK64
    )


def signed_result(value: int) -> bytes:
    return struct.pack("<q", value)


def reference_records() -> tuple[list[bytes], bytes, Counter[int]]:
    raw = VECTORS.read_bytes()
    if sha256(raw) != VECTORS_SHA256:
        raise ValueError("reference/vectors.txt SHA-256 mismatch")
    records: list[bytes] = []
    expected = bytearray()
    counts: Counter[int] = Counter()
    for line_number, raw_line in enumerate(raw.decode("ascii").splitlines(), 1):
        fields = raw_line.split()
        if not fields:
            continue
        kind = fields[0]
        if kind == "MUL" and len(fields) == 4:
            operation = 15
            a, b, result = map(signed, fields[1:])
            records.append(protocol_record(operation, a, b))
            expected.extend(signed_result(result))
        elif kind == "DIV1" and len(fields) == 3:
            operation = 16
            divisor, result = map(signed, fields[1:])
            records.append(protocol_record(operation, 1 << 48, divisor))
            expected.extend(signed_result(result))
        elif kind == "EXP" and len(fields) == 3:
            operation = 18
            value, result = map(signed, fields[1:])
            records.append(protocol_record(operation, value))
            expected.extend(signed_result(result))
        elif kind == "ISQ" and len(fields) == 3:
            operation = 17
            value, result = map(signed, fields[1:])
            records.append(protocol_record(operation, value))
            expected.extend(signed_result(result))
        elif kind == "RNG" and len(fields) == 4:
            operation = 20
            previous, following, uniform = map(signed, fields[1:])
            records.append(protocol_record(operation, previous))
            expected.extend(struct.pack("<QQ", following & MASK64, uniform & MASK64))
        else:
            raise ValueError(f"unsupported vector line {line_number}: {raw_line!r}")
        counts[operation] += 1
    return records, bytes(expected), counts


def randomized_records() -> list[bytes]:
    rng = random.Random(0x1648BF8)
    records: list[bytes] = []
    edges = (0, 1, 2, 0xFF, 0x100, (1 << 63) - 1, 1 << 63, MASK64)
    for operation in (1, 2, 4, 5, 6, 11, 13):
        for left in edges:
            for right in edges:
                records.append(protocol_record(operation, left, right))
        for _ in range(128):
            records.append(
                protocol_record(operation, rng.getrandbits(64), rng.getrandbits(64))
            )
    for operation in (7, 8, 9):
        for count in (0, 1, 7, 8, 15, 16, 31, 32, 47, 48, 55, 56, 63, 64, 65, 127):
            for value in edges:
                records.append(protocol_record(operation, value, count))
    for value in edges:
        records.append(protocol_record(3, value))
        records.append(protocol_record(10, value))
        records.append(protocol_record(12, value))
    for _ in range(256):
        activation = rng.getrandbits(64)
        code = rng.randrange(-(1 << 15), 1 << 15)
        records.append(protocol_record(14, activation, code & 0xFFFF))
    for _ in range(256):
        records.append(
            protocol_record(19, rng.getrandbits(64), rng.randrange(256))
        )
    for value in edges:
        records.append(protocol_record(21, value))
        records.append(protocol_record(22, value))
    for _ in range(128):
        value = rng.getrandbits(64)
        records.append(protocol_record(21, value))
        records.append(protocol_record(22, value))
    for code in (0, 1, -1, 15, 16, 255, 256, 32767, -32768, -32767):
        records.append(protocol_record(23, code & 0xFFFF))
    for _ in range(256):
        records.append(protocol_record(23, rng.randrange(1 << 16)))
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    vector_records, vector_expected, counts = reference_records()
    extra = randomized_records()
    all_records = vector_records + extra
    payload = b"".join(all_records)
    completed = subprocess.run(
        (str(arguments.oracle),),
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(completed.stderr.decode("utf-8", "replace"))
    if completed.stdout[: len(vector_expected)] != vector_expected:
        raise SystemExit("C oracle disagrees with reference/vectors.txt")
    expected_size = sum(OUTPUT_SIZES[record[0]] for record in all_records)
    if len(completed.stdout) != expected_size:
        raise SystemExit("C oracle emitted an unexpected result length")
    output = arguments.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "input.bin").write_bytes(payload)
    (output / "expected.bin").write_bytes(completed.stdout)
    manifest = [
        f"source=reference/vectors.txt",
        f"source_sha256={VECTORS_SHA256}",
        f"vector_records={len(vector_records)}",
        f"randomized_records={len(extra)}",
        f"total_records={len(all_records)}",
        f"input_bytes={len(payload)}",
        f"input_sha256={sha256(payload)}",
        f"expected_bytes={len(completed.stdout)}",
        f"expected_sha256={sha256(completed.stdout)}",
    ]
    for operation in sorted(counts):
        manifest.append(f"vector_operation_{operation}={counts[operation]}")
    (output / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="ascii")
    print("\n".join(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
