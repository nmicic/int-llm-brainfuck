#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Prove generic positive-transfer and queue idioms reach fast paths."""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from test_runner import QueueSourceBuilder, STATS


OPT_TRACE = re.compile(
    rb"BF_OPT transfer_loops=([0-9]+) queue_shifts=([0-9]+) "
    rb"linear_blocks=([0-9]+)\n"
)


def invoke(
    runner: Path,
    program: Path,
    payload: bytes,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        (str(runner), "--stats", str(program)),
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )


def traced_statistics(
    stderr: bytes,
) -> tuple[re.Match[bytes], re.Match[bytes]]:
    lines = stderr.splitlines(keepends=True)
    if len(lines) != 2:
        raise AssertionError(stderr)
    optimization = OPT_TRACE.fullmatch(lines[0])
    statistics = STATS.fullmatch(lines[1])
    if optimization is None or statistics is None:
        raise AssertionError(stderr)
    return optimization, statistics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--trace-runner", required=True, type=Path)
    arguments = parser.parse_args()
    runner = arguments.runner.resolve()
    trace_runner = arguments.trace_runner.resolve()
    payload = bytes(
        (0, 1, 2, 127, 128, 254, 255, 19, 0, 211, 7, 88, 4, 0, 93)
    )
    stride = 3

    with tempfile.TemporaryDirectory() as directory:
        for left in (True, False):
            program = Path(directory) / (
                "queue-left.bf" if left else "queue-right.bf"
            )
            program.write_bytes(
                QueueSourceBuilder().program(
                    17, len(payload), stride, left=left
                )
            )
            expected = (
                payload[stride:] + bytes(stride)
                if left
                else bytes(stride) + payload[:-stride]
            )
            baseline = invoke(runner, program, payload)
            traced = invoke(trace_runner, program, payload)
            if baseline.returncode != 0:
                raise AssertionError(baseline.stderr)
            if traced.returncode != 0:
                raise AssertionError(traced.stderr)
            if baseline.stdout != expected or traced.stdout != expected:
                raise AssertionError("queue output differs from BF8 semantics")
            baseline_stats = STATS.fullmatch(baseline.stderr)
            optimization, traced_stats = traced_statistics(traced.stderr)
            if baseline_stats is None:
                raise AssertionError("runner statistics are malformed")
            if (
                int(optimization.group(1)) == 0
                or int(optimization.group(2)) != 1
            ):
                raise AssertionError("queue fast path was not recognized")
            if baseline_stats.groups() != traced_stats.groups():
                raise AssertionError("queue fast path changed exact statistics")
            print(
                "BF_QUEUE_OPT_TEST=PASS "
                f"direction={'left' if left else 'right'} "
                f"executed_opcodes={baseline_stats.group(1).decode()} "
                f"max_cell={baseline_stats.group(2).decode()}"
            )

        positive_transfer = Path(directory) / "positive-transfer.bf"
        positive_transfer.write_bytes(b"+++++[->+<]>.\n")
        baseline = invoke(runner, positive_transfer, b"")
        traced = invoke(trace_runner, positive_transfer, b"")
        baseline_stats = STATS.fullmatch(baseline.stderr)
        optimization, traced_stats = traced_statistics(traced.stderr)
        if (
            baseline.returncode != 0
            or traced.returncode != 0
            or baseline.stdout != b"\x05"
            or traced.stdout != b"\x05"
            or baseline_stats is None
        ):
            raise AssertionError("positive transfer execution differs")
        if (
            int(optimization.group(1)) != 1
            or int(optimization.group(2)) != 0
        ):
            raise AssertionError("positive-offset transfer was not recognized")
        if baseline_stats.groups() != traced_stats.groups():
            raise AssertionError("positive transfer changed exact statistics")
        print(
            "BF_TRANSFER_OPT_TEST=PASS direction=positive "
            f"executed_opcodes={baseline_stats.group(1).decode()} "
            f"max_cell={baseline_stats.group(2).decode()}"
        )

        linear_program = Path(directory) / "linear-block.bf"
        linear_program.write_bytes(b"+>++<-.\n")
        baseline = invoke(runner, linear_program, b"")
        traced = invoke(trace_runner, linear_program, b"")
        baseline_stats = STATS.fullmatch(baseline.stderr)
        optimization, traced_stats = traced_statistics(traced.stderr)
        if (
            baseline.returncode != 0
            or traced.returncode != 0
            or baseline.stdout != b"\x00"
            or traced.stdout != b"\x00"
            or baseline_stats is None
        ):
            raise AssertionError("linear block execution differs")
        if tuple(map(int, optimization.groups())) != (0, 0, 1):
            raise AssertionError("linear block was not recognized exactly once")
        if baseline_stats.groups() != traced_stats.groups():
            raise AssertionError("linear block changed exact statistics")
        print(
            "BF_LINEAR_OPT_TEST=PASS "
            f"executed_opcodes={baseline_stats.group(1).decode()} "
            f"max_cell={baseline_stats.group(2).decode()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
