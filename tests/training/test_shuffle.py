#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exact small gates for the Brainfuck document shuffle."""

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

from gen_train import generate_shuffle_diagnostic  # noqa: E402


MASK64 = (1 << 64) - 1
RUNNER = ""
RUN_U16 = False
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def xorshift64(state: int) -> int:
    state ^= (state << 13) & MASK64
    state ^= state >> 7
    state ^= (state << 17) & MASK64
    return state & MASK64


def expected_shuffle(documents: int) -> tuple[int, list[int]]:
    state = 42
    order = list(range(documents))
    for index in range(documents - 1, 0, -1):
        state = xorshift64(state)
        selected = state % (index + 1)
        order[index], order[selected] = order[selected], order[index]
    return state, order


class TrainingShuffleBrainfuck(unittest.TestCase):
    def assert_shuffle(self, documents: int) -> None:
        payload = b"a\n" * (documents - 1) + b"a"
        state, order = expected_shuffle(documents)
        expected = (
            b"BFSH"
            + struct.pack("<H", documents)
            + struct.pack("<Q", state)
            + b"".join(struct.pack("<H", value) for value in order)
        )
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "shuffle.bf"
            generate_shuffle_diagnostic(
                program,
                None,
                len(payload),
                documents,
            )
            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                input=payload,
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
                f"SHUFFLE_CASE documents={documents} "
                f"elapsed_seconds={match.group(1).decode()} "
                f"executed_opcodes={match.group(2).decode()} "
                f"max_cell={match.group(3).decode()}"
            )

    def test_one_document_consumes_no_rng(self) -> None:
        self.assert_shuffle(1)

    def test_two_documents(self) -> None:
        self.assert_shuffle(2)

    def test_eight_documents(self) -> None:
        self.assert_shuffle(8)

    def test_u16_index_path(self) -> None:
        if not RUN_U16:
            self.skipTest("u16 path is a remote performance gate")
        self.assert_shuffle(257)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--include-u16", action="store_true")
    arguments, unittest_arguments = parser.parse_known_args()
    global RUNNER, RUN_U16
    RUNNER = str(Path(arguments.runner).resolve())
    RUN_U16 = arguments.include_u16
    program = unittest.main(
        argv=[sys.argv[0], *unittest_arguments], exit=False
    )
    return 0 if program.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
