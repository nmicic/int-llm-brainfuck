#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run an integrated Brainfuck stop-after trainer against pinned BFS2."""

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


DATASET_BYTES = 228_145
DATASET_SHA256 = (
    "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d"
)
SNAPSHOT_HASHES = {
    1: "ad94f09db41fd73e5b073f588decc1bfd60e1c2d405e6f632708db827f41471f",
    20: "e6e3d64c845473b06ba34942456c2c689f895e5ca269e2486583930706431ced",
}
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_arrays(path: Path) -> tuple[train_snapshot.Snapshot, dict[int, bytes]]:
    snapshot = train_snapshot.parse(path)
    source = path.read_bytes()
    offset = train_snapshot.HEADER.size
    arrays = {kind: bytearray() for kind in train_snapshot.ARRAY_KINDS}
    for tensor_index, (_, expected_count) in enumerate(train_snapshot.TENSORS):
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
            size = count * 8
            arrays[expected_kind].extend(source[offset : offset + size])
            offset += size
    if offset != len(source):
        raise ValueError("snapshot has trailing bytes")
    return snapshot, {kind: bytes(value) for kind, value in arrays.items()}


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
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--stop-after", required=True, type=int)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=2_592_000)
    arguments = parser.parse_args()
    if arguments.stop_after not in SNAPSHOT_HASHES:
        raise ValueError("stop-after fixture is not pinned")
    dataset = arguments.dataset.read_bytes()
    if len(dataset) != DATASET_BYTES or sha256(dataset) != DATASET_SHA256:
        raise ValueError("training dataset pin differs")
    snapshot, arrays = snapshot_arrays(arguments.snapshot)
    if snapshot.sha256 != SNAPSHOT_HASHES[arguments.stop_after]:
        raise ValueError("post-step snapshot hash differs")
    if snapshot.completed_steps != arguments.stop_after:
        raise ValueError("post-step snapshot boundary differs")
    expected = b"BFSS" + b"".join(
        (
            struct.pack("<Q", snapshot.completed_steps),
            bytes((snapshot.sequence_length,)),
            struct.pack("<q", snapshot.loss),
            struct.pack("<Q", snapshot.rng_state),
            struct.pack("<q", snapshot.beta1_pow),
            struct.pack("<q", snapshot.beta2_pow),
            struct.pack("<q", snapshot.learning_rate),
            arrays[1],
            arrays[2],
            arrays[3],
            arrays[4],
        )
    )

    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    actual_path = output_directory / "stop.actual.bin"
    stats_path = output_directory / "stop.stats"
    with (
        arguments.dataset.open("rb") as dataset_stream,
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
                stdin=dataset_stream,
                stdout=actual_stream,
                stderr=stats_stream,
                timeout=arguments.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"stop-after BF gate timed out after {arguments.timeout}s; "
                f"partial_output={actual_path} stats={stats_path}"
            ) from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"stop-after BF gate exited {completed.returncode}: "
            f"{stats_path.read_text('utf-8', 'replace')}"
        )
    stats = stats_path.read_bytes()
    if STATS.fullmatch(stats) is None:
        raise RuntimeError(f"invalid Brainfuck stats: {stats!r}")
    actual = actual_path.read_bytes()
    if actual != expected:
        mismatch = first_mismatch(actual, expected)
        raise RuntimeError(
            f"stop-after output differs at byte {mismatch}; "
            f"actual={len(actual)} expected={len(expected)}"
        )
    print(stats.decode("ascii"), end="")
    print(
        f"TRAINING_STOP_AFTER_BF=PASS steps={arguments.stop_after} "
        f"bytes={len(actual)} sha256={sha256(actual)} "
        f"loss_raw={snapshot.loss}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
