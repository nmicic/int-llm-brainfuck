#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Curated differential gate for the Phase 2 Brainfuck primitives."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


RECORD_BYTES = 33
RESULT_BYTES = 32
DEFAULT_INDICES = (0, 62, 155, 236, 312, 405, 478, 582)
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=7_200)
    parser.add_argument(
        "--indices",
        default=",".join(str(index) for index in DEFAULT_INDICES),
    )
    arguments = parser.parse_args()
    indices = tuple(int(value) for value in arguments.indices.split(","))
    fixture_input = (arguments.fixture_dir / "primitives-input.bin").read_bytes()
    fixture_expected = (
        arguments.fixture_dir / "primitives-expected.bin"
    ).read_bytes()
    record_count = len(fixture_input) // RECORD_BYTES
    if (
        len(fixture_input) % RECORD_BYTES
        or len(fixture_expected) != record_count * RESULT_BYTES
    ):
        raise ValueError("training primitive fixture geometry differs")
    if not indices or any(index < 0 or index >= record_count for index in indices):
        raise ValueError("training primitive subset index is out of range")
    payload = b"".join(
        fixture_input[index * RECORD_BYTES : (index + 1) * RECORD_BYTES]
        for index in indices
    )
    expected = b"".join(
        fixture_expected[index * RESULT_BYTES : (index + 1) * RESULT_BYTES]
        for index in indices
    )
    completed = subprocess.run(
        (str(arguments.runner.resolve()), "--stats", str(arguments.program.resolve())),
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=arguments.timeout,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Brainfuck runner exited {completed.returncode}: "
            f"{completed.stderr.decode('utf-8', 'replace')}"
        )
    if STATS.fullmatch(completed.stderr) is None:
        raise RuntimeError(f"invalid Brainfuck stats: {completed.stderr!r}")
    if completed.stdout != expected:
        mismatch = next(
            (
                offset
                for offset, pair in enumerate(
                    zip(completed.stdout, expected, strict=False)
                )
                if pair[0] != pair[1]
            ),
            min(len(completed.stdout), len(expected)),
        )
        record = mismatch // RESULT_BYTES
        raise RuntimeError(
            f"training primitive mismatch at subset record {record} "
            f"(fixture index {indices[record]}), byte {mismatch % RESULT_BYTES}"
        )
    print(completed.stderr.decode("ascii"), end="")
    print(
        "TRAINING_PRIMITIVES_SMOKE=PASS "
        f"records={len(indices)} indices={','.join(map(str, indices))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
