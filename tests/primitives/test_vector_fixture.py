#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Run the complete converted primitive corpus under optimized BF8."""

from __future__ import annotations

import argparse
import concurrent.futures
import re
import subprocess
import time
from pathlib import Path


RECORD_BYTES = 17
OUTPUT_SIZES = {
    1: 8, 2: 8, 3: 8, 4: 1, 5: 1, 6: 1, 7: 8, 8: 8,
    9: 8, 10: 1, 11: 8, 12: 8, 13: 16, 14: 8, 15: 8,
    16: 8, 17: 8, 18: 8, 19: 8, 20: 16, 21: 21, 22: 16,
    23: 8,
}
SHARDS = (
    ("mul", 0, 4_525, 0, 36_200, 15),
    ("div1", 4_525, 6_541, 36_200, 52_328, 16),
    ("exp", 6_541, 9_056, 52_328, 72_448, 18),
    ("isq", 9_056, 11_650, 72_448, 93_200, 17),
    ("rng", 11_650, 11_750, 93_200, 94_800, 20),
    ("randomized", 11_750, 14_552, 94_800, 117_520, None),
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


def validate_boundaries(payload: bytes, expected: bytes) -> None:
    if len(payload) != SHARDS[-1][2] * RECORD_BYTES:
        raise ValueError("primitive input length does not match pinned record count")
    offsets = [0]
    for record_index in range(len(payload) // RECORD_BYTES):
        operation = payload[record_index * RECORD_BYTES]
        if operation not in OUTPUT_SIZES:
            raise ValueError(
                f"unknown operation {operation} at record {record_index}"
            )
        offsets.append(offsets[-1] + OUTPUT_SIZES[operation])
    if offsets[-1] != len(expected):
        raise ValueError("primitive output sizes do not match expected fixture")
    for name, start, end, output_start, output_end, operation in SHARDS:
        if offsets[start] != output_start or offsets[end] != output_end:
            raise ValueError(f"pinned {name} shard output boundary mismatch")
        if operation is not None and any(
            payload[index * RECORD_BYTES] != operation
            for index in range(start, end)
        ):
            raise ValueError(f"pinned {name} shard operation boundary mismatch")


def run_shard(
    runner: Path,
    program: Path,
    payload: bytes,
    expected: bytes,
    output_dir: Path,
    timeout: int,
    shard: tuple[str, int, int, int, int, int | None],
) -> tuple[str, bytes, float, int, int] | str:
    name, start, end, output_start, output_end, _ = shard
    output_path = output_dir / f"{name}.actual.bin"
    stats_path = output_dir / f"{name}.stats"
    shard_payload = payload[start * RECORD_BYTES : end * RECORD_BYTES]
    with output_path.open("wb") as output_stream, stats_path.open("wb") as stats_stream:
        try:
            completed = subprocess.run(
                (str(runner), "--stats", str(program)),
                input=shard_payload,
                stdout=output_stream,
                stderr=stats_stream,
                check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return (
                f"primitive shard {name} timed out after {timeout} seconds; "
                f"partial_output={output_path} stats={stats_path}"
            )
    if completed.returncode != 0:
        diagnostic = stats_path.read_bytes().decode("utf-8", "replace")
        return f"primitive shard {name} failed ({completed.returncode}): {diagnostic}"
    actual = output_path.read_bytes()
    wanted = expected[output_start:output_end]
    if actual != wanted:
        mismatch = first_mismatch(actual, wanted)
        return (
            f"primitive shard {name} mismatch at shard byte {mismatch}: "
            f"actual={len(actual)} expected={len(wanted)} output={output_path}"
        )
    stats = stats_path.read_bytes()
    match = STATS.fullmatch(stats)
    if match is None:
        return f"invalid primitive shard {name} stats line: {stats!r}"
    return (
        name,
        stats,
        float(match.group(1)),
        int(match.group(2)),
        int(match.group(3)),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=21600)
    parser.add_argument("--jobs", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.timeout <= 0:
        parser.error("--timeout must be positive")
    if arguments.jobs <= 0:
        parser.error("--jobs must be positive")
    payload = (arguments.fixture_dir / "input.bin").read_bytes()
    expected = (arguments.fixture_dir / "expected.bin").read_bytes()
    try:
        validate_boundaries(payload, expected)
    except ValueError as error:
        print(error)
        return 1
    output_dir = arguments.fixture_dir / "shards"
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    results: list[tuple[str, bytes, float, int, int] | str] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(arguments.jobs, len(SHARDS))
    ) as executor:
        futures = [
            executor.submit(
                run_shard,
                arguments.runner,
                arguments.program,
                payload,
                expected,
                output_dir,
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
    typed_results = [result for result in results if not isinstance(result, str)]
    actual_path = arguments.fixture_dir / "actual.bin"
    with actual_path.open("wb") as stream:
        for name, *_ in typed_results:
            stream.write((output_dir / f"{name}.actual.bin").read_bytes())
    actual = actual_path.read_bytes()
    if actual != expected:
        mismatch = first_mismatch(actual, expected)
        print(
            f"primitive concatenation mismatch at byte {mismatch}: "
            f"actual={len(actual)} expected={len(expected)} output={actual_path}"
        )
        return 1
    for name, stats, *_ in typed_results:
        print(f"PRIMITIVE_SHARD name={name}")
        print(stats.decode("ascii"), end="")
    print(
        f"PRIMITIVE_CORPUS elapsed_seconds={time.monotonic() - started:.9f} "
        f"executed_opcodes={sum(result[3] for result in typed_results)} "
        f"max_cell={max(result[4] for result in typed_results)} "
        f"shards={len(typed_results)}"
    )
    print("PRIMITIVE_VECTORS=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
