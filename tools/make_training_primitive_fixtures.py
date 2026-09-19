#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Build/check deterministic Phase 2 primitive records with the C oracle."""

from __future__ import annotations

import argparse
import hashlib
import random
import struct
import subprocess
from collections import Counter
from pathlib import Path


MASK64 = (1 << 64) - 1
FP_ONE = 1 << 48
INT64_MAX = (1 << 63) - 1
INT64_MIN = -(1 << 63)
RECORD_BYTES = 33
RESULT_BYTES = 32
OPERATIONS = {
    24: "safe_log",
    25: "sqrt_fast",
    26: "sincos",
    27: "gaussian",
    28: "shuffle8",
    29: "loss_text",
    30: "round_f12",
    31: "compute_pi",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record(operation: int, *operands: int) -> bytes:
    values = (*operands, 0, 0, 0, 0)[:4]
    return bytes((operation,)) + struct.pack(
        "<4Q", *(value & MASK64 for value in values)
    )


def build_records() -> list[bytes]:
    rng = random.Random(0xBFF20001)
    records: list[bytes] = []

    log_edges = (
        -10 * FP_ONE, -1, 0, 1, 2, 3, 4, 5,
        FP_ONE // 100_000_000, FP_ONE // 2, FP_ONE, 2 * FP_ONE,
        10 * FP_ONE, INT64_MAX,
    )
    records.extend(record(24, value) for value in log_edges)
    records.extend(record(24, rng.randrange(1, 16 * FP_ONE)) for _ in range(48))

    sqrt_edges = (
        INT64_MIN, -1, 0, 1, 2, 3, 4, FP_ONE // 1_000_000,
        FP_ONE // 2, FP_ONE, 2 * FP_ONE, 8 * FP_ONE, INT64_MAX,
    )
    records.extend(record(25, value) for value in sqrt_edges)
    records.extend(record(25, rng.randrange(0, 1 << 62)) for _ in range(48))

    angles = tuple(step * FP_ONE // 8 for step in range(-32, 33))
    records.extend(record(26, angle) for angle in angles)
    records.extend(
        record(26, rng.randrange(-4 * FP_ONE, 4 * FP_ONE)) for _ in range(48)
    )

    states = (0, 1, 42, MASK64, 0x123456789ABCDEF0)
    gaussian_parameters = (
        (0, 0),
        (0, FP_ONE // 50),
        (FP_ONE, FP_ONE // 2),
        (-FP_ONE, FP_ONE),
    )
    for state in states:
        for mean, deviation in gaussian_parameters:
            records.append(record(27, state, mean, deviation))
    for _ in range(48):
        records.append(
            record(
                27,
                rng.getrandbits(64),
                rng.randrange(-2 * FP_ONE, 2 * FP_ONE),
                rng.randrange(0, 2 * FP_ONE),
            )
        )

    for state in states:
        for length in range(9):
            records.append(record(28, state, length))
    for _ in range(48):
        records.append(record(28, rng.getrandbits(64), rng.randrange(9)))

    loss_edges = (
        INT64_MIN, -10 * FP_ONE, -FP_ONE, -(3 << 43), -(1 << 43),
        -(1 << 43) - 1, -(1 << 43) + 1, -1, 0, 1,
        (1 << 43) - 1, 1 << 43, (1 << 43) + 1,
        (3 << 43) - 1, 3 << 43, (3 << 43) + 1,
        FP_ONE, 917_212_313_132_735, 643_470_880_369_209, INT64_MAX,
    )
    records.extend(record(29, value) for value in loss_edges)
    records.extend(
        record(29, rng.randrange(-16 * FP_ONE, 16 * FP_ONE)) for _ in range(48)
    )

    half = 1 << 35
    quantum = 1 << 36
    rounding_edges = (
        INT64_MIN, INT64_MIN + half - 1, INT64_MIN + half,
        -quantum - half - 1, -quantum - half, -quantum - half + 1,
        -half - 1, -half, -half + 1, -1, 0, 1,
        half - 1, half, half + 1,
        quantum + half - 1, quantum + half, quantum + half + 1,
        INT64_MAX - half, INT64_MAX - half + 1, INT64_MAX,
    )
    records.extend(record(30, value) for value in rounding_edges)
    records.extend(record(30, rng.randrange(INT64_MIN, INT64_MAX + 1)) for _ in range(96))
    records.append(record(31))
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    records = build_records()
    payload = b"".join(records)
    completed = subprocess.run(
        (str(arguments.oracle.resolve()),),
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode("utf-8", "replace"))
    if len(payload) != len(records) * RECORD_BYTES:
        raise RuntimeError("Phase 2 primitive input length differs")
    if len(completed.stdout) != len(records) * RESULT_BYTES:
        raise RuntimeError("Phase 2 primitive output length differs")

    counts = Counter(record_bytes[0] for record_bytes in records)
    manifest_lines = [
        "schema=phase2-primitives-v1",
        f"records={len(records)}",
        f"record_bytes={RECORD_BYTES}",
        f"result_bytes={RESULT_BYTES}",
        f"input_bytes={len(payload)}",
        f"input_sha256={sha256(payload)}",
        f"expected_bytes={len(completed.stdout)}",
        f"expected_sha256={sha256(completed.stdout)}",
    ]
    for operation, name in OPERATIONS.items():
        manifest_lines.append(f"operation_{operation}_{name}={counts[operation]}")
    manifest = ("\n".join(manifest_lines) + "\n").encode("ascii")
    outputs = {
        "primitives-input.bin": payload,
        "primitives-expected.bin": completed.stdout,
        "primitives-manifest.txt": manifest,
    }
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in outputs.items():
        destination = arguments.output_dir / filename
        if arguments.check:
            if not destination.is_file() or destination.read_bytes() != data:
                raise RuntimeError(f"fixture differs: {destination}")
        else:
            destination.write_bytes(data)
    print("\n".join(manifest_lines))
    print("TRAINING_PRIMITIVE_FIXTURES=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
