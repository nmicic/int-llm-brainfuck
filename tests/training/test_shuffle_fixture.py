#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run the complete pinned document shuffle under Brainfuck."""

from __future__ import annotations

import argparse
import hashlib
import re
import struct
import subprocess
from pathlib import Path


DATASET_BYTES = 228_145
DATASET_DOCUMENTS = 32_033
DATASET_SHA256 = (
    "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d"
)
MASK64 = (1 << 64) - 1
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def xorshift64(state: int) -> int:
    state ^= (state << 13) & MASK64
    state ^= state >> 7
    state ^= (state << 17) & MASK64
    return state & MASK64


def expected_output() -> bytes:
    state = 42
    order = list(range(DATASET_DOCUMENTS))
    for index in range(DATASET_DOCUMENTS - 1, 0, -1):
        state = xorshift64(state)
        selected = state % (index + 1)
        order[index], order[selected] = order[selected], order[index]
    return (
        b"BFSH"
        + struct.pack("<H", DATASET_DOCUMENTS)
        + struct.pack("<Q", state)
        + b"".join(struct.pack("<H", value) for value in order)
    )


def first_mismatch(actual: bytes, expected: bytes) -> int:
    return next(
        (
            index
            for index, pair in enumerate(zip(actual, expected, strict=False))
            if pair[0] != pair[1]
        ),
        min(len(actual), len(expected)),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=21_600)
    arguments = parser.parse_args()
    payload = arguments.dataset.read_bytes()
    if len(payload) != DATASET_BYTES or sha256(payload) != DATASET_SHA256:
        raise ValueError("training dataset does not match the canonical pin")
    expected = expected_output()
    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    actual_path = output_directory / "shuffle.actual.bin"
    stats_path = output_directory / "shuffle.stats"
    with (
        arguments.dataset.open("rb") as dataset,
        actual_path.open("wb") as actual_stream,
        stats_path.open("wb") as stats_stream,
    ):
        try:
            completed = subprocess.run(
                (
                    str(arguments.runner.resolve()),
                    "--stats",
                    str(arguments.program.resolve()),
                ),
                stdin=dataset,
                stdout=actual_stream,
                stderr=stats_stream,
                timeout=arguments.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"shuffle BF gate timed out after {arguments.timeout}s; "
                f"partial_output={actual_path} stats={stats_path}"
            ) from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"shuffle BF gate exited {completed.returncode}: "
            f"{stats_path.read_text('utf-8', 'replace')}"
        )
    stats = stats_path.read_bytes()
    if STATS.fullmatch(stats) is None:
        raise RuntimeError(f"invalid Brainfuck stats: {stats!r}")
    actual = actual_path.read_bytes()
    if actual != expected:
        mismatch = first_mismatch(actual, expected)
        raise RuntimeError(
            f"shuffle BF output differs at byte {mismatch}; "
            f"actual={len(actual)} expected={len(expected)}"
        )
    print(stats.decode("ascii"), end="")
    print(
        f"TRAINING_SHUFFLE_OUTPUT bytes={len(actual)} sha256={sha256(actual)} "
        f"documents={DATASET_DOCUMENTS}"
    )
    print("TRAINING_SHUFFLE_BF=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
