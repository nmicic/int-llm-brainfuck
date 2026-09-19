#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run the pinned first complete Brainfuck Adam update against BFS2."""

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

from test_forward_fixture import first_training_tokens  # noqa: E402


GRADIENT_SNAPSHOT_SHA256 = (
    "64cfdde80970ebf3682520847c2df741124f55d8c15db1e6de54738dbb1fe409"
)
POST_STEP_SNAPSHOT_SHA256 = (
    "ad94f09db41fd73e5b073f588decc1bfd60e1c2d405e6f632708db827f41471f"
)
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_arrays(
    path: Path,
    expected_sha256: str,
) -> tuple[dict[int, bytes], train_snapshot.Snapshot]:
    snapshot = train_snapshot.parse(path)
    if snapshot.sha256 != expected_sha256:
        raise ValueError(f"{path.name} hash differs")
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
            payload = source[offset : offset + count * 8]
            arrays[expected_kind].extend(payload)
            offset += len(payload)
    expected_bytes = train_snapshot.PARAMETER_COUNT * 8
    if offset != len(source) or any(
        len(payload) != expected_bytes for payload in arrays.values()
    ):
        raise ValueError("snapshot array payload differs")
    return {kind: bytes(payload) for kind, payload in arrays.items()}, snapshot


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
    parser.add_argument("--gradient-snapshot", required=True, type=Path)
    parser.add_argument("--post-step-snapshot", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=172_800)
    arguments = parser.parse_args()

    initial, gradient_snapshot = extract_arrays(
        arguments.gradient_snapshot,
        GRADIENT_SNAPSHOT_SHA256,
    )
    updated, post_step_snapshot = extract_arrays(
        arguments.post_step_snapshot,
        POST_STEP_SNAPSHOT_SHA256,
    )
    if gradient_snapshot.loss != post_step_snapshot.loss:
        raise ValueError("first-step snapshot losses differ")
    positions, document, token_ids = first_training_tokens(arguments.dataset)
    padded_tokens = bytes((*token_ids, *(0 for _ in range(9 - len(token_ids)))))
    runner_input = initial[1] + bytes((positions,)) + padded_tokens
    expected = b"BFAD" + b"".join(
        (
            struct.pack("<q", post_step_snapshot.loss),
            struct.pack("<q", post_step_snapshot.beta1_pow),
            struct.pack("<q", post_step_snapshot.beta2_pow),
            struct.pack("<q", post_step_snapshot.learning_rate),
            updated[1],
            updated[2],
            updated[3],
            updated[4],
        )
    )

    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    actual_path = output_directory / "update.actual.bin"
    stats_path = output_directory / "update.stats"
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
                input=runner_input,
                stdout=actual_stream,
                stderr=stats_stream,
                timeout=arguments.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"update BF gate timed out after {arguments.timeout}s; "
                f"partial_output={actual_path} stats={stats_path}"
            ) from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"update BF gate exited {completed.returncode}: "
            f"{stats_path.read_text('utf-8', 'replace')}"
        )
    stats = stats_path.read_bytes()
    if STATS.fullmatch(stats) is None:
        raise RuntimeError(f"invalid Brainfuck stats: {stats!r}")
    actual = actual_path.read_bytes()
    if actual != expected:
        mismatch = first_mismatch(actual, expected)
        raise RuntimeError(
            f"update output differs at byte {mismatch}; "
            f"actual={len(actual)} expected={len(expected)}"
        )
    print(
        f"TRAINING_UPDATE_INPUT document={document.decode('ascii')} "
        f"positions={positions} parameter_bytes={len(initial[1])}"
    )
    print(stats.decode("ascii"), end="")
    print(
        f"TRAINING_UPDATE_OUTPUT bytes={len(actual)} "
        f"sha256={sha256(actual)} parameters={train_snapshot.PARAMETER_COUNT} "
        f"loss_raw={post_step_snapshot.loss}"
    )
    print("TRAINING_UPDATE_BF=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
