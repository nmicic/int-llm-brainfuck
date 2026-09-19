#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Convert a pinned trace stage to compact raw words."""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "reference/trace.txt"
TRACE_SHA256 = "892e969f2c911afac7d5536b2d003a68d79aebcf3c65822515c2ff33c0775e37"
STAGES = {
    "x0pre": (1, 32),
    "x0": (2, 32),
    "xn": (3, 32),
    "qkv": (4, 96),
    "attention": (5, 28),
    "ao": (6, 32),
    "xmid": (7, 32),
    "xnm": (8, 32),
    "h1pre": (9, 128),
    "h1relu": (10, 128),
    "xout": (11, 32),
    "logits": (12, 27),
    "aodynamic": (13, 32),
    "aodynamic1": (13, 32),
    "sample0": (14, 29),
}


def trace_record(stage_id: int, values: list[int]) -> bytes:
    return (
        b"BFTR"
        + bytes((stage_id,))
        + len(values).to_bytes(2, "little")
        + b"".join(
            struct.pack("<Q", value & ((1 << 64) - 1))
            for value in values
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=tuple(STAGES), required=True)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    raw = TRACE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != TRACE_SHA256:
        raise ValueError("reference/trace.txt SHA-256 mismatch")
    stage_id, expected_count = STAGES[arguments.stage]
    values: list[int] = []
    if arguments.stage == "qkv":
        wanted_names = ("q", "k", "v")
    elif arguments.stage == "attention":
        wanted_names = ("dot", "al", "amx", "aexp", "asm", "ainv", "aw")
    elif arguments.stage == "h1relu":
        wanted_names = ("h1pre",)
    elif arguments.stage in ("aodynamic", "aodynamic1"):
        wanted_names = ("ao",)
    else:
        wanted_names = (arguments.stage,)
    sample_record: list[int] | None = None
    trace_position = "1" if arguments.stage == "aodynamic1" else "0"
    for line in raw.decode("ascii").splitlines():
        fields = line.split()
        if (
            arguments.stage == "sample0"
            and len(fields) == 5
            and fields[0:3] == ["P", "0", "0"]
        ):
            values.append(int(fields[4], 10))
            continue
        if (
            arguments.stage == "sample0"
            and len(fields) == 9
            and fields[0:3] == ["S", "0", "0"]
        ):
            sample_record = [int(fields[4], 10), int(fields[8], 10)]
            continue
        if (
            arguments.stage == "logits"
            and len(fields) == 5
            and fields[0:3] == ["L", "0", "0"]
        ):
            values.append(int(fields[4], 10))
            continue
        if (
            len(fields) == 7
            and fields[0] == "T"
            and fields[1:3] == ["0", trace_position]
            and fields[3] in wanted_names
        ):
            values.append(int(fields[6], 10))
    if arguments.stage == "h1relu":
        values = [value if value > 0 else 0 for value in values]
    if arguments.stage == "sample0":
        if sample_record is None:
            raise ValueError("missing position-zero sample trace")
        values.extend(sample_record)
    if len(values) != expected_count:
        raise ValueError(
            f"trace count for {arguments.stage}: {len(values)} != {expected_count}"
        )
    result = trace_record(stage_id, values)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_bytes(result)
    print(f"stage={arguments.stage} values={len(values)} bytes={len(result)}")
    print(f"sha256={hashlib.sha256(result).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
