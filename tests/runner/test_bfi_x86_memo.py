#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Differential fuzzing for the native runner's balanced BF8 memo loops."""

from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path


STATS = re.compile(
    rb"BF_STATS elapsed_seconds=[0-9]+(?:\.[0-9]+)? "
    rb"executed_opcodes=([0-9]+) max_cell=([0-9]+)\n"
)
ERROR = re.compile(rb"^BF_ERROR ([a-z_]+):")


def invoke(
    runner: Path, source: bytes, payload: bytes
) -> subprocess.CompletedProcess[bytes]:
    with tempfile.NamedTemporaryFile(suffix=".bf", delete=False) as stream:
        stream.write(source)
        program = Path(stream.name)
    try:
        return subprocess.run(
            (str(runner), "--stats", str(program)),
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=45,
            check=False,
        )
    finally:
        program.unlink(missing_ok=True)


def clear_block(width: int, positive: bool) -> str:
    seed = "+" * width if not positive else "-" * width
    loop = "[-]" if not positive else "[+]"
    return ">" + seed + loop + "<"


def build_case(rng: random.Random, index: int) -> tuple[bytes, bytes]:
    outer = rng.randrange(9, 24)
    inner = rng.randrange(1, 16)
    blocks = rng.randrange(18, 42)
    body = ["-"]
    for block in range(blocks):
        width = rng.randrange(1, 16)
        body.append(clear_block(width, (index + block) % 5 == 0))
        if block % 7 == 0:
            # A nested balanced transfer with both target and origin reset.
            body.append(">+++[->+<]>[-]<<")
    inner_loop = "[" + "".join(body) + "]"
    # Cell 4 is updated outside the memo candidate, so the candidate's complete
    # key is identical on every outer iteration after its warm-up threshold.
    source = (
        "+" * outer
        + "[>"
        + "+" * inner
        + inner_loop
        + ">>>+<<<<-]>>>>.<<<<"
    )
    # Add a zero-entry copy of the same large loop and an input-dependent
    # balanced loop at a different base.  Both finish at the original anchor.
    source += ">[" + "".join(body) + "]<"
    source += ">>>>>,[" + "".join(body) + "]<<<<<"
    source += ">>>>.<<<<\n"
    payload = bytes((rng.randrange(0, 8),))
    return source.encode("ascii"), payload


def check_memo_bound_fault(baseline_runner: Path, candidate_runner: Path) -> None:
    # The body is statically balanced and large enough to be a memo candidate,
    # but its first operation reaches relative cell -1.  The cache must refuse
    # the base and let ordinary execution report pointer_underflow.
    body = "<" + "+[-]" * 40 + ">-"
    source = ("+[" + body + "]\n").encode("ascii")
    baseline = invoke(baseline_runner, source, b"")
    candidate = invoke(candidate_runner, source, b"")
    baseline_error = ERROR.match(baseline.stderr)
    candidate_error = ERROR.match(candidate.stderr)
    if (
        baseline.returncode != candidate.returncode
        or baseline.stdout != candidate.stdout
        or baseline_error is None
        or candidate_error is None
        or baseline_error.group(1) != b"pointer_underflow"
        or candidate_error.group(1) != baseline_error.group(1)
    ):
        raise AssertionError(
            "memo-bound pointer fault differs: "
            f"baseline={baseline!r} candidate={candidate!r}"
        )


def check_pathological_nesting(
    baseline_runner: Path, candidate_runner: Path
) -> None:
    # Memo analysis must conservatively abandon a candidate before recursive
    # source nesting can exhaust the code generator's C stack.  Ordinary BF
    # execution still accepts the program and skips its zero-entry outer loop.
    depth = 4_096
    source = b"[" * depth + b"+" + b"]" * depth + b"\n"
    baseline = invoke(baseline_runner, source, b"")
    candidate = invoke(candidate_runner, source, b"")
    baseline_stats = STATS.fullmatch(baseline.stderr)
    candidate_stats = STATS.fullmatch(candidate.stderr)
    if (
        baseline.returncode != candidate.returncode
        or baseline.stdout != candidate.stdout
        or baseline_stats is None
        or candidate_stats is None
        or baseline_stats.groups() != candidate_stats.groups()
    ):
        raise AssertionError(
            "pathological nesting differs: "
            f"baseline={baseline!r} candidate={candidate!r}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--cases", type=int, default=200)
    arguments = parser.parse_args()
    if arguments.cases < 1:
        raise ValueError("cases must be positive")
    check_memo_bound_fault(arguments.baseline, arguments.candidate)
    check_pathological_nesting(arguments.baseline, arguments.candidate)
    rng = random.Random(0xBFA864)
    total_source = 0
    for index in range(arguments.cases):
        source, payload = build_case(rng, index)
        total_source += len(source)
        baseline = invoke(arguments.baseline, source, payload)
        candidate = invoke(arguments.candidate, source, payload)
        baseline_stats = STATS.fullmatch(baseline.stderr)
        candidate_stats = STATS.fullmatch(candidate.stderr)
        if (
            baseline.returncode != candidate.returncode
            or baseline.stdout != candidate.stdout
            or baseline_stats is None
            or candidate_stats is None
            or baseline_stats.groups() != candidate_stats.groups()
        ):
            diagnostic = Path(tempfile.gettempdir()) / (
                f"bfi-x86-memo-failure-{os.getuid()}-{index}.bf"
            )
            diagnostic.write_bytes(source)
            raise AssertionError(
                f"case={index} source={diagnostic} "
                f"baseline_exit={baseline.returncode} "
                f"candidate_exit={candidate.returncode} "
                f"baseline_stdout={baseline.stdout!r} "
                f"candidate_stdout={candidate.stdout!r} "
                f"baseline_stderr={baseline.stderr!r} "
                f"candidate_stderr={candidate.stderr!r}"
            )
    print(
        "BF_X86_MEMO_FUZZ=PASS "
        f"cases={arguments.cases} error_cases=1 nesting_cases=1 "
        f"source_bytes={total_source} seed=0xBFA864"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
