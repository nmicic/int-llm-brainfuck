#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run the complete Phase 2 primitive corpus under optimized BF8."""

from __future__ import annotations

import argparse
import concurrent.futures
import re
import subprocess
import time
from pathlib import Path


RECORD_BYTES = 33
RESULT_BYTES = 32
SHARDS = (
    ("safe_log_00_08", 0, 8),
    ("safe_log_08_16", 8, 16),
    ("safe_log_16_24", 16, 24),
    ("safe_log_24_32", 24, 32),
    ("safe_log_32_40", 32, 40),
    ("safe_log_40_48", 40, 48),
    ("safe_log_48_56", 48, 56),
    ("safe_log_56_62", 56, 62),
    ("sqrt_fast", 62, 123),
    ("sincos", 123, 236),
    ("gaussian", 236, 304),
    ("shuffle8", 304, 397),
    ("loss_text", 397, 465),
    ("round_f12", 465, 582),
    ("compute_pi", 582, 583),
)
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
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


def run_shard(
    runner: Path,
    program: Path,
    payload: bytes,
    expected: bytes,
    output_directory: Path,
    timeout: int,
    shard: tuple[str, int, int],
) -> tuple[str, float, int, int] | str:
    name, start, end = shard
    output_path = output_directory / f"{name}.actual.bin"
    stats_path = output_directory / f"{name}.stats"
    shard_payload = payload[start * RECORD_BYTES : end * RECORD_BYTES]
    wanted = expected[start * RESULT_BYTES : end * RESULT_BYTES]
    with output_path.open("wb") as output, stats_path.open("wb") as stats:
        try:
            completed = subprocess.run(
                (str(runner), "--stats", str(program)),
                input=shard_payload,
                stdout=output,
                stderr=stats,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                f"training primitive shard {name} timed out after {timeout}s; "
                f"partial_output={output_path} stats={stats_path}"
            )
    if completed.returncode != 0:
        diagnostic = stats_path.read_text("utf-8", "replace")
        return f"training primitive shard {name} failed: {diagnostic}"
    actual = output_path.read_bytes()
    if actual != wanted:
        mismatch = first_mismatch(actual, wanted)
        return (
            f"training primitive shard {name} mismatch at byte {mismatch}; "
            f"actual={len(actual)} expected={len(wanted)} output={output_path}"
        )
    match = STATS.fullmatch(stats_path.read_bytes())
    if match is None:
        return f"training primitive shard {name} has invalid stats"
    return (
        name,
        float(match.group(1)),
        int(match.group(2)),
        int(match.group(3)),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=21_600)
    parser.add_argument("--jobs", type=int, default=3)
    arguments = parser.parse_args()
    if arguments.timeout <= 0 or arguments.jobs <= 0:
        parser.error("--timeout and --jobs must be positive")
    runner = arguments.runner.resolve()
    program = arguments.program.resolve()
    payload = (arguments.fixture_dir / "primitives-input.bin").read_bytes()
    expected = (
        arguments.fixture_dir / "primitives-expected.bin"
    ).read_bytes()
    if (
        len(payload) != SHARDS[-1][2] * RECORD_BYTES
        or len(expected) != SHARDS[-1][2] * RESULT_BYTES
    ):
        raise ValueError("training primitive fixture geometry differs")
    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    results: list[tuple[str, float, int, int] | str] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(arguments.jobs, len(SHARDS))
    ) as executor:
        futures = [
            executor.submit(
                run_shard,
                runner,
                program,
                payload,
                expected,
                output_directory,
                arguments.timeout,
                shard,
            )
            for shard in SHARDS
        ]
        for future in futures:
            results.append(future.result())
    failures = [result for result in results if isinstance(result, str)]
    if failures:
        print("\n".join(failures))
        return 1
    passed = [result for result in results if not isinstance(result, str)]
    actual_path = output_directory / "all.actual.bin"
    with actual_path.open("wb") as output:
        for name, *_ in passed:
            output.write((output_directory / f"{name}.actual.bin").read_bytes())
    actual = actual_path.read_bytes()
    if actual != expected:
        raise RuntimeError(
            f"concatenated training primitive output differs at "
            f"{first_mismatch(actual, expected)}"
        )
    for name, elapsed, opcodes, max_cell in passed:
        print(
            f"TRAINING_PRIMITIVE_SHARD name={name} "
            f"elapsed_seconds={elapsed:.9f} executed_opcodes={opcodes} "
            f"max_cell={max_cell}"
        )
    print(
        f"TRAINING_PRIMITIVE_CORPUS "
        f"elapsed_seconds={time.monotonic() - started:.9f} "
        f"executed_opcodes={sum(result[2] for result in passed)} "
        f"max_cell={max(result[3] for result in passed)} "
        f"records={SHARDS[-1][2]} shards={len(passed)}"
    )
    print("TRAINING_PRIMITIVE_VECTORS=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
