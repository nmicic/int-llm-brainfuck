#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run complete Brainfuck parameter initialization against BFS2."""

from __future__ import annotations

import argparse
import hashlib
import re
import struct
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools import train_snapshot  # noqa: E402


DATASET_DOCUMENTS = 32_033
FORWARD_SNAPSHOT_SHA256 = (
    "16b3dcffd41af4896bfdb7676c1214abd412dff0784fb6e59be9d20206776ed4"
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


def post_shuffle_state() -> int:
    state = 42
    for _ in range(DATASET_DOCUMENTS - 1, 0, -1):
        state = xorshift64(state)
    return state


def expected_output(path: Path) -> bytes:
    snapshot = train_snapshot.parse(path)
    if snapshot.sha256 != FORWARD_SNAPSHOT_SHA256:
        raise ValueError("first-forward snapshot hash differs")
    source = path.read_bytes()
    offset = train_snapshot.HEADER.size
    parameters = bytearray()
    for tensor_index, (_, expected_count) in enumerate(
        train_snapshot.TENSORS
    ):
        for expected_kind in train_snapshot.ARRAY_KINDS:
            actual_tensor, actual_kind, count = (
                train_snapshot.ARRAY_HEADER.unpack_from(source, offset)
            )
            offset += train_snapshot.ARRAY_HEADER.size
            if (actual_tensor, actual_kind, count) != (
                tensor_index,
                expected_kind,
                expected_count,
            ):
                raise ValueError("snapshot array order differs")
            payload = source[offset : offset + count * 8]
            if expected_kind == 1:
                parameters.extend(payload)
            offset += len(payload)
    if offset != len(source):
        raise ValueError("snapshot has trailing bytes")
    return b"BFPI" + struct.pack("<Q", snapshot.rng_state) + parameters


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
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=28_800)
    arguments = parser.parse_args()
    initial_state = post_shuffle_state()
    if initial_state != 0xDD60BCB132DA1DB7:
        raise ValueError("post-shuffle RNG state differs")
    expected = expected_output(arguments.snapshot)
    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    actual_path = output_directory / "parameter-init.actual.bin"
    stats_path = output_directory / "parameter-init.stats"
    with (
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
                input=struct.pack("<Q", initial_state),
                stdout=actual_stream,
                stderr=stats_stream,
                timeout=arguments.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"parameter-init BF gate timed out after {arguments.timeout}s; "
                f"partial_output={actual_path} stats={stats_path}"
            ) from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"parameter-init BF gate exited {completed.returncode}: "
            f"{stats_path.read_text('utf-8', 'replace')}"
        )
    stats = stats_path.read_bytes()
    if STATS.fullmatch(stats) is None:
        raise RuntimeError(f"invalid Brainfuck stats: {stats!r}")
    actual = actual_path.read_bytes()
    if actual != expected:
        mismatch = first_mismatch(actual, expected)
        raise RuntimeError(
            f"parameter-init output differs at byte {mismatch}; "
            f"actual={len(actual)} expected={len(expected)}"
        )
    print(stats.decode("ascii"), end="")
    print(
        f"TRAINING_PARAMETER_INIT_OUTPUT bytes={len(actual)} "
        f"sha256={sha256(actual)} parameters={train_snapshot.PARAMETER_COUNT}"
    )
    print("TRAINING_PARAMETER_INIT_BF=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
