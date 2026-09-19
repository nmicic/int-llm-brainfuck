#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Check exact native opcode statistics beyond the unsigned 64-bit range."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path


STATS = re.compile(
    rb"BF_STATS elapsed_seconds=[0-9]+(?:\.[0-9]+)? "
    rb"executed_opcodes=([0-9]+) max_cell=([0-9]+)\n"
)


def nested_source(depth: int, padding: int) -> bytes:
    # Every loop body has at least 32 optimized IR instructions, so repeated
    # inner calls exercise cached 128-bit deltas.  Each [-] sees a zero cell.
    body = ">" + "[-]" * padding + "<-"
    for _ in range(depth):
        body = ">-[" + body + "]" + "[-]" * padding + "<-"
    return ("-[" + body + "]\n").encode("ascii")


def expected_count(depth: int, padding: int) -> int:
    # Base iteration: >, padding zero-entry [, <, -, and the closing ].
    loop_count = 1 + 255 * (padding + 4)
    # Each containing iteration adds >, -, padding zero-entry [, <, -, and
    # its own closing ]; the nested loop count already includes its closing ].
    for _ in range(depth):
        loop_count = 1 + 255 * (loop_count + padding + 5)
    return 1 + loop_count  # Leading '-' initializes the outer control to 255.


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--codegen", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    arguments = parser.parse_args()

    depth = 7
    padding = 40
    source = nested_source(depth, padding)
    expected = expected_count(depth, padding)
    if expected <= (1 << 64) - 1:
        raise AssertionError("fixture does not cross the 64-bit boundary")

    with tempfile.NamedTemporaryFile(suffix=".bf", delete=False) as stream:
        stream.write(source)
        program = Path(stream.name)
    environment = os.environ.copy()
    environment.update(
        {
            "BF_X86_CODEGEN": str(arguments.codegen),
            "BF_X86_RUNTIME_OBJECT": str(arguments.runtime),
            "BF_X86_CACHE": str(arguments.cache),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    try:
        completed = subprocess.run(
            (str(arguments.runner), "--stats", str(program)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            check=False,
            timeout=120,
        )
    finally:
        program.unlink(missing_ok=True)
    match = STATS.fullmatch(completed.stderr)
    if (
        completed.returncode != 0
        or completed.stdout != b""
        or match is None
        or int(match.group(1)) != expected
        or int(match.group(2)) != depth + 1
    ):
        raise AssertionError(
            f"128-bit counter differs: expected={expected} result={completed!r}"
        )
    print(
        "BF_X86_COUNTER_128=PASS "
        f"executed_opcodes={expected} max_cell={depth + 1} "
        f"source_bytes={len(source)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
