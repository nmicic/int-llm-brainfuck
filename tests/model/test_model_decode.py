#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Compare Brainfuck MGWI decoding with the pinned decoded-model oracle."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


STATS = re.compile(
    rb"BF_STATS elapsed_seconds=[0-9]+(?:\.[0-9]+)? "
    rb"executed_opcodes=[1-9][0-9]* max_cell=[0-9]+\n"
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--expected", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=300)
    arguments = parser.parse_args()
    if arguments.timeout <= 0:
        parser.error("--timeout must be positive")

    completed = subprocess.run(
        (str(arguments.runner), "--stats", str(arguments.program)),
        input=arguments.model.read_bytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=arguments.timeout,
    )
    if completed.returncode != 0:
        print(completed.stderr.decode("utf-8", "replace"), end="")
        return 1
    expected = arguments.expected.read_bytes()
    if completed.stdout != expected:
        mismatch = first_mismatch(completed.stdout, expected)
        print(
            f"model decode mismatch at byte {mismatch}: "
            f"actual_bytes={len(completed.stdout)} expected_bytes={len(expected)}"
        )
        if mismatch < len(completed.stdout) and mismatch < len(expected):
            print(
                f"actual=0x{completed.stdout[mismatch]:02x} "
                f"expected=0x{expected[mismatch]:02x}"
            )
        return 1
    if STATS.fullmatch(completed.stderr) is None:
        print(f"invalid model decode stats line: {completed.stderr!r}")
        return 1
    print(completed.stderr.decode("ascii"), end="")
    print("MODEL_DECODE=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
