#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exact small gates for Brainfuck parameter initialization."""

from __future__ import annotations

import argparse
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gen_train_init import generate  # noqa: E402
from bfgen import BrainfuckBuilder  # noqa: E402
from bfops import BFOperations, LinearScratchPool  # noqa: E402
from trainops import (  # noqa: E402
    FP_ONE_RAW,
    STD_02_RAW,
    emit_indexed_parameter_store,
    parameter_init_layout,
)


MASK64 = (1 << 64) - 1
RUNNER = ""
RUN_RADIX = False
RUN_WIDE_RADIX = False
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def xorshift64(state: int) -> int:
    state ^= (state << 13) & MASK64
    state ^= state >> 7
    state ^= (state << 17) & MASK64
    return state & MASK64


def expected_initialization(
    initial_state: int,
    segments: tuple[tuple[int, int], ...],
) -> bytes:
    state = initial_state
    parameters = []
    for count, deviation in segments:
        for _ in range(count):
            total = 0
            for _ in range(12):
                state = xorshift64(state)
                total += state >> 16
            centered = total - 6 * FP_ONE_RAW
            parameters.append((deviation * centered) >> 48)
    return (
        b"BFPI"
        + struct.pack("<Q", state)
        + b"".join(struct.pack("<q", value) for value in parameters)
    )


class ParameterInitializationBrainfuck(unittest.TestCase):
    def assert_initialization(
        self,
        initial_state: int,
        segments: tuple[tuple[int, int], ...],
    ) -> None:
        expected = expected_initialization(initial_state, segments)
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "parameter-init.bf"
            generate(program, None, segments)
            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                input=struct.pack("<Q", initial_state),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            match = STATS.fullmatch(completed.stderr)
            self.assertIsNotNone(match, completed.stderr)
            self.assertEqual(completed.stdout, expected)
            assert match is not None
            print(
                f"PARAM_INIT_CASE parameters={sum(c for c, _ in segments)} "
                f"elapsed_seconds={match.group(1).decode()} "
                f"executed_opcodes={match.group(2).decode()} "
                f"max_cell={match.group(3).decode()}"
            )

    def test_one_gaussian(self) -> None:
        self.assert_initialization(42, ((1, STD_02_RAW),))

    def test_segment_switches_consume_zero_deviation_draws(self) -> None:
        self.assert_initialization(
            0xDD60BCB132DA1DB7,
            ((2, STD_02_RAW), (1, 0), (1, STD_02_RAW)),
        )

    def test_radix_16_store_boundary(self) -> None:
        if not RUN_RADIX:
            self.skipTest("radix boundary is a remote performance gate")
        self.assert_initialization(42, ((17, STD_02_RAW),))

    def test_wide_indexed_store_boundaries(self) -> None:
        if not RUN_WIDE_RADIX:
            self.skipTest("wide radix boundaries are a remote source gate")
        value = 0x0123456789ABCDEF
        for index in (256, 4_096):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as directory:
                layout = parameter_init_layout(index + 1)
                program = Path(directory) / f"indexed-store-{index}.bf"
                builder = BrainfuckBuilder(streaming=True)
                try:
                    for region in (layout.index, layout.gaussian):
                        for cell in range(region.start, region.end):
                            builder.move_to(cell)
                            builder.emit(",")
                    ops = BFOperations(
                        builder,
                        LinearScratchPool(
                            layout.fixed_scratch.start,
                            layout.fixed_scratch.length,
                        ),
                    )
                    emit_indexed_parameter_store(builder, layout, ops)
                    for cell in range(
                        layout.parameters.start, layout.parameters.end
                    ):
                        builder.move_to(cell)
                        builder.emit(".")
                    builder.write(program)
                finally:
                    builder.close()
                completed = subprocess.run(
                    (RUNNER, "--stats", str(program)),
                    input=struct.pack("<HQ", index, value),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIsNotNone(STATS.fullmatch(completed.stderr))
                expected = bytearray((index + 1) * 8)
                struct.pack_into("<Q", expected, index * 8, value)
                self.assertEqual(completed.stdout, expected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--include-radix", action="store_true")
    parser.add_argument("--include-wide-radix", action="store_true")
    arguments, unittest_arguments = parser.parse_known_args()
    global RUNNER, RUN_RADIX, RUN_WIDE_RADIX
    RUNNER = str(Path(arguments.runner).resolve())
    RUN_RADIX = arguments.include_radix
    RUN_WIDE_RADIX = arguments.include_wide_radix
    program = unittest.main(
        argv=[sys.argv[0], *unittest_arguments], exit=False
    )
    return 0 if program.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
