#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Measure representative gated BF primitive calls with exact runner stats."""

from __future__ import annotations

import argparse
import re
import struct
import subprocess
from pathlib import Path


MASK64 = (1 << 64) - 1
FP_ONE = 1 << 48
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([0-9]+) max_cell=([0-9]+)\n"
)
CASES = (
    ("packed_mul", 14, 0x123456789ABC, (-1234) & MASK64),
    ("fp_mul", 15, 5 << 46, (-3 << 47) & MASK64),
    ("fp_div", 16, FP_ONE, 3 * FP_ONE),
    ("inv_sqrt", 17, 8 * FP_ONE, 0),
    ("safe_exp", 18, (-FP_ONE) & MASK64, 0),
    ("fnv_step", 19, 0xCBF29CE484222325, ord("A")),
    ("rng_uniform", 20, 42, 0),
)


def record(operation: int, left: int, right: int) -> bytes:
    return bytes((operation,)) + struct.pack(
        "<QQ", left & MASK64, right & MASK64
    )


def invoke(
    command: tuple[str, ...], payload: bytes, timeout: int
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        command,
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=timeout,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=900)
    arguments = parser.parse_args()
    if arguments.timeout <= 0:
        parser.error("--timeout must be positive")

    runner = str(arguments.runner.resolve())
    oracle = str(arguments.oracle.resolve())
    program = str(arguments.program.resolve())
    for name, operation, left, right in CASES:
        payload = record(operation, left, right)
        expected = invoke((oracle,), payload, 30)
        actual = invoke(
            (runner, "--stats", program), payload, arguments.timeout
        )
        if expected.returncode != 0 or expected.stderr:
            raise SystemExit(f"C oracle failed for {name}: {expected.stderr!r}")
        if actual.returncode != 0 or actual.stdout != expected.stdout:
            raise SystemExit(
                f"BF benchmark correctness failed for {name}: "
                f"status={actual.returncode} stderr={actual.stderr!r}"
            )
        match = STATS.fullmatch(actual.stderr)
        if match is None:
            raise SystemExit(f"invalid BF stats for {name}: {actual.stderr!r}")
        print(
            f"PRIMITIVE_BENCH name={name} "
            f"elapsed_seconds={match.group(1).decode()} "
            f"executed_opcodes={match.group(2).decode()} "
            f"max_cell={match.group(3).decode()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
