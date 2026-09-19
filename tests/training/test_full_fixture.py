#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run the complete Brainfuck trainer against all pinned Phase 2 outputs."""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools import mgw_precision, split_training_stream  # noqa: E402


DATASET_BYTES = 228_145
DATASET_SHA256 = (
    "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d"
)
TRANSCRIPT_BYTES = 155_509
TRANSCRIPT_SHA256 = (
    "f08ab58cf3c44bfca056b3504733c5993ce2b491c295b0d055feb202d4116823"
)
WIDE_SHA256 = (
    "466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb"
)
F12_SHA256 = (
    "742cbd6d0b750bf3d164a23d97390171e3fe545ee9d87a2b0e843d3d8d1ae9f4"
)
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_exact(actual: Path, expected: Path, label: str) -> None:
    if actual.read_bytes() != expected.read_bytes():
        raise RuntimeError(f"{label} differs: actual={actual} expected={expected}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--expected-transcript", required=True, type=Path)
    parser.add_argument("--expected-wide", required=True, type=Path)
    parser.add_argument("--expected-f12", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=31_536_000)
    arguments = parser.parse_args()

    if (
        arguments.dataset.stat().st_size != DATASET_BYTES
        or sha256(arguments.dataset) != DATASET_SHA256
    ):
        raise ValueError("training dataset pin differs")
    expected_pins = (
        (
            arguments.expected_transcript,
            TRANSCRIPT_BYTES,
            TRANSCRIPT_SHA256,
            "transcript",
        ),
        (arguments.expected_wide, 115_576, WIDE_SHA256, "wide checkpoint"),
        (arguments.expected_f12, 115_576, F12_SHA256, "F12 checkpoint"),
    )
    for path, size, digest, label in expected_pins:
        if path.stat().st_size != size or sha256(path) != digest:
            raise ValueError(f"expected {label} pin differs")

    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    stream_path = output_directory / "training.bft1"
    stats_path = output_directory / "training.stats"
    transcript_path = output_directory / "training.transcript.txt"
    wide_path = output_directory / "model-wide.mgw"
    f12_path = output_directory / "model-f12.mgw"
    independent_f12_path = output_directory / "model-f12-independent.mgw"

    with (
        arguments.dataset.open("rb") as dataset_stream,
        stream_path.open("wb") as output_stream,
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
                stdout=output_stream,
                stderr=stats_stream,
                timeout=arguments.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"full BF training gate timed out after "
                f"{arguments.timeout}s; partial_stream={stream_path} "
                f"stats={stats_path}"
            ) from error
    if completed.returncode != 0:
        raise RuntimeError(
            f"full BF training gate exited {completed.returncode}: "
            f"{stats_path.read_text('utf-8', 'replace')}"
        )
    stats = stats_path.read_bytes()
    if STATS.fullmatch(stats) is None:
        raise RuntimeError(f"invalid Brainfuck stats: {stats!r}")

    for derived in (
        transcript_path,
        wide_path,
        f12_path,
        independent_f12_path,
    ):
        derived.unlink(missing_ok=True)
    with stream_path.open("rb") as source:
        result = split_training_stream.split(
            source,
            transcript_path,
            wide_path,
            f12_path,
        )
    if (
        result.transcript_bytes != TRANSCRIPT_BYTES
        or result.transcript_sha256 != TRANSCRIPT_SHA256
        or result.wide_sha256 != WIDE_SHA256
        or result.f12_sha256 != F12_SHA256
        or result.transcript_chunks != 5_022
    ):
        raise RuntimeError(f"complete BFT1 pins differ: {result}")
    compare_exact(
        transcript_path, arguments.expected_transcript, "training transcript"
    )
    compare_exact(wide_path, arguments.expected_wide, "wide checkpoint")
    compare_exact(f12_path, arguments.expected_f12, "F12 checkpoint")

    quantization = mgw_precision.quantize_mgw(
        wide_path,
        independent_f12_path,
        12,
    )
    compare_exact(
        f12_path,
        independent_f12_path,
        "independently rounded F12 checkpoint",
    )
    if quantization.total_weights != 14_272:
        raise RuntimeError("independent F12 conversion weight count differs")

    print(stats.decode("ascii"), end="")
    print(
        f"TRAINING_FULL_OUTPUT stream_bytes={stream_path.stat().st_size} "
        f"stream_sha256={sha256(stream_path)} "
        f"transcript_bytes={result.transcript_bytes} "
        f"transcript_sha256={result.transcript_sha256} "
        f"wide_sha256={result.wide_sha256} f12_sha256={result.f12_sha256} "
        f"transcript_chunks={result.transcript_chunks}"
    )
    print("TRAINING_FULL_BF=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
