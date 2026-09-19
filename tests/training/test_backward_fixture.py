#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run the pinned first complete backward pass under Brainfuck."""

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
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_parameters_and_gradients(
    path: Path,
) -> tuple[bytes, bytes, train_snapshot.Snapshot]:
    snapshot = train_snapshot.parse(path)
    if snapshot.sha256 != GRADIENT_SNAPSHOT_SHA256:
        raise ValueError("first-gradient snapshot hash differs")
    source = path.read_bytes()
    offset = train_snapshot.HEADER.size
    parameters = bytearray()
    gradients = bytearray()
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
            if expected_kind == 1:
                parameters.extend(payload)
            elif expected_kind == 2:
                gradients.extend(payload)
            offset += len(payload)
    expected_bytes = train_snapshot.PARAMETER_COUNT * 8
    if (
        offset != len(source)
        or len(parameters) != expected_bytes
        or len(gradients) != expected_bytes
    ):
        raise ValueError("snapshot parameter/gradient payload differs")
    return bytes(parameters), bytes(gradients), snapshot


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
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=86_400)
    arguments = parser.parse_args()

    parameters, gradients, snapshot = extract_parameters_and_gradients(
        arguments.snapshot
    )
    positions, document, token_ids = first_training_tokens(arguments.dataset)
    padded_tokens = bytes((*token_ids, *(0 for _ in range(9 - len(token_ids)))))
    runner_input = parameters + bytes((positions,)) + padded_tokens
    expected = b"BFBW" + struct.pack("<q", snapshot.loss) + gradients

    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    actual_path = output_directory / "backward.actual.bin"
    stats_path = output_directory / "backward.stats"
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
                f"backward BF gate timed out after {arguments.timeout}s; "
                f"partial_output={actual_path} stats={stats_path}"
            ) from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"backward BF gate exited {completed.returncode}: "
            f"{stats_path.read_text('utf-8', 'replace')}"
        )
    stats = stats_path.read_bytes()
    if STATS.fullmatch(stats) is None:
        raise RuntimeError(f"invalid Brainfuck stats: {stats!r}")
    actual = actual_path.read_bytes()
    if actual != expected:
        mismatch = first_mismatch(actual, expected)
        raise RuntimeError(
            f"backward output differs at byte {mismatch}; "
            f"actual={len(actual)} expected={len(expected)}"
        )
    print(
        f"TRAINING_BACKWARD_INPUT document={document.decode('ascii')} "
        f"positions={positions} parameter_bytes={len(parameters)}"
    )
    print(stats.decode("ascii"), end="")
    print(
        f"TRAINING_BACKWARD_OUTPUT bytes={len(actual)} "
        f"sha256={sha256(actual)} gradients={train_snapshot.PARAMETER_COUNT} "
        f"loss_raw={snapshot.loss}"
    )
    print("TRAINING_BACKWARD_BF=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
