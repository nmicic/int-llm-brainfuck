#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run the pinned first whole-sequence forward/loss under Brainfuck."""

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
DATASET_DOCUMENTS = 32_033
DATASET_SHA256 = "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d"
FORWARD_SNAPSHOT_SHA256 = (
    "16b3dcffd41af4896bfdb7676c1214abd412dff0784fb6e59be9d20206776ed4"
)
POST_SHUFFLE_STATE = 0xDD60BCB132DA1DB7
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


def extract_parameters(path: Path) -> tuple[bytes, train_snapshot.Snapshot]:
    snapshot = train_snapshot.parse(path)
    if snapshot.sha256 != FORWARD_SNAPSHOT_SHA256:
        raise ValueError("first-forward snapshot hash differs")
    source = path.read_bytes()
    offset = train_snapshot.HEADER.size
    parameters = bytearray()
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
            offset += len(payload)
    if offset != len(source) or len(parameters) != train_snapshot.PARAMETER_COUNT * 8:
        raise ValueError("snapshot parameter payload differs")
    return bytes(parameters), snapshot


def first_training_tokens(dataset_path: Path) -> tuple[int, bytes, list[int]]:
    payload = dataset_path.read_bytes()
    if len(payload) != DATASET_BYTES or sha256(payload) != DATASET_SHA256:
        raise ValueError("training dataset pin differs")
    documents = []
    for line in payload.split(b"\n"):
        retained = line.rstrip(b"\r")
        if retained:
            documents.append(retained)
    if len(documents) != DATASET_DOCUMENTS:
        raise ValueError("training dataset document count differs")

    state = 42
    order = list(range(DATASET_DOCUMENTS))
    for index in range(DATASET_DOCUMENTS - 1, 0, -1):
        state = xorshift64(state)
        selected = state % (index + 1)
        order[index], order[selected] = order[selected], order[index]
    if state != POST_SHUFFLE_STATE:
        raise ValueError("post-shuffle RNG state differs")

    vocabulary = sorted(set(b"".join(documents)))
    if len(vocabulary) != 26:
        raise ValueError("training tokenizer differs")
    bos = len(vocabulary)
    document = documents[order[0]]
    token_ids = [bos, *(vocabulary.index(byte) for byte in document), bos]
    positions = min(8, len(document) + 1)
    token_ids = token_ids[: positions + 1]
    if order[0] != 10_908 or document != b"kalyse":
        raise ValueError("first shuffled training document differs")
    if positions != 7 or token_ids != [26, 10, 0, 11, 24, 18, 4, 26]:
        raise ValueError("first training token sequence differs")
    return positions, document, token_ids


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
    parser.add_argument("--timeout", type=int, default=21_600)
    arguments = parser.parse_args()

    parameters, snapshot = extract_parameters(arguments.snapshot)
    positions, document, token_ids = first_training_tokens(arguments.dataset)
    padded_tokens = bytes((*token_ids, *(0 for _ in range(9 - len(token_ids)))))
    runner_input = parameters + bytes((positions,)) + padded_tokens
    expected = b"BFFW" + bytes((positions,)) + struct.pack("<q", snapshot.loss)

    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    actual_path = output_directory / "forward.actual.bin"
    stats_path = output_directory / "forward.stats"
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
                f"forward BF gate timed out after {arguments.timeout}s; "
                f"partial_output={actual_path} stats={stats_path}"
            ) from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"forward BF gate exited {completed.returncode}: "
            f"{stats_path.read_text('utf-8', 'replace')}"
        )
    stats = stats_path.read_bytes()
    if STATS.fullmatch(stats) is None:
        raise RuntimeError(f"invalid Brainfuck stats: {stats!r}")
    actual = actual_path.read_bytes()
    if actual != expected:
        mismatch = first_mismatch(actual, expected)
        raise RuntimeError(
            f"forward output differs at byte {mismatch}; "
            f"actual={len(actual)} expected={len(expected)}"
        )
    print(
        f"TRAINING_FORWARD_INPUT document={document.decode('ascii')} "
        f"positions={positions} parameter_bytes={len(parameters)}"
    )
    print(stats.decode("ascii"), end="")
    print(
        f"TRAINING_FORWARD_OUTPUT bytes={len(actual)} sha256={sha256(actual)} "
        f"loss_raw={snapshot.loss}"
    )
    print("TRAINING_FORWARD_BF=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
