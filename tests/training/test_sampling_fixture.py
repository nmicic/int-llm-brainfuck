#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run final-model Brainfuck sampling against the pinned training transcript."""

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

from tools import mgw_precision  # noqa: E402


MODEL_BYTES = 115_576
MODEL_SHA256 = (
    "466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb"
)
TRANSCRIPT_SHA256 = (
    "f08ab58cf3c44bfca056b3504733c5993ce2b491c295b0d055feb202d4116823"
)
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_input(path: Path) -> bytes:
    raw = path.read_bytes()
    info = mgw_precision.parse_mgw(path)
    parameters = bytearray()
    tokenizer: list[int] = []
    rng_state = b""
    for tensor in info.tensors:
        payload = raw[
            tensor.data_offset : tensor.data_offset + tensor.byte_size
        ]
        if tensor.is_weight:
            parameters.extend(payload)
        elif tensor.name == "tokenizer.uchars":
            tokenizer = [
                value[0] for value in struct.iter_unpack("<q", payload)
            ]
        elif tensor.name == "rng.state":
            rng_state = payload
    if len(parameters) != 14_272 * 8 or len(rng_state) != 8:
        raise ValueError("final model payload geometry differs")
    seen = bytearray(256)
    for value in tokenizer:
        if not 1 <= value <= 255 or seen[value]:
            raise ValueError("final model tokenizer differs")
        seen[value] = 1
    config = struct.pack("<HH", len(tokenizer), len(tokenizer) + 1)
    return bytes(parameters) + bytes(seen) + config + rng_state


def expected_output(transcript: Path) -> bytes:
    source = transcript.read_bytes()
    if sha256_bytes(source) != TRANSCRIPT_SHA256:
        raise ValueError("training transcript pin differs")
    lines = source.splitlines(keepends=True)
    samples = lines[-20:]
    if (
        len(samples) != 20
        or not samples[0].startswith(b"sample  1: ")
        or not samples[-1].startswith(b"sample 20: ")
    ):
        raise ValueError("training transcript sample tail differs")
    return b"BFSA" + b"".join(
        bytes((1,)) + struct.pack("<I", len(line)) + line
        for line in samples
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=604_800)
    arguments = parser.parse_args()

    model = arguments.model.read_bytes()
    if len(model) != MODEL_BYTES or sha256_bytes(model) != MODEL_SHA256:
        raise ValueError("final wide-model pin differs")
    runner_input = model_input(arguments.model)
    expected = expected_output(arguments.transcript)
    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    actual_path = output_directory / "sampling.actual.bin"
    stats_path = output_directory / "sampling.stats"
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
                f"sampling BF gate timed out after {arguments.timeout}s; "
                f"partial_output={actual_path} stats={stats_path}"
            ) from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"sampling BF gate exited {completed.returncode}: "
            f"{stats_path.read_text('utf-8', 'replace')}"
        )
    stats = stats_path.read_bytes()
    if STATS.fullmatch(stats) is None:
        raise RuntimeError(f"invalid Brainfuck stats: {stats!r}")
    actual = actual_path.read_bytes()
    if actual != expected:
        mismatch = next(
            (
                index
                for index, pair in enumerate(
                    zip(actual, expected, strict=False)
                )
                if pair[0] != pair[1]
            ),
            min(len(actual), len(expected)),
        )
        raise RuntimeError(
            f"sampling output differs at byte {mismatch}; "
            f"actual={len(actual)} expected={len(expected)}"
        )
    print(stats.decode("ascii"), end="")
    print(
        f"TRAINING_SAMPLING_OUTPUT bytes={len(actual)} "
        f"sha256={sha256_bytes(actual)} samples=20"
    )
    print("TRAINING_SAMPLING_BF=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
