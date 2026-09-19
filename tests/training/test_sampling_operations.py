#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Small exact Brainfuck gates for Phase 2 runtime tokenizer inversion."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bfgen import BrainfuckBuilder  # noqa: E402
from bfops import BFOperations, LinearScratchPool  # noqa: E402
from layout import TapeAllocator  # noqa: E402
from train_sample import emit_token_id_to_character  # noqa: E402


RUNNER = ""
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


class TrainingSamplingOperationTests(unittest.TestCase):
    def test_runtime_sorted_token_ids_map_back_to_bytes(self) -> None:
        vocabulary = (13, 65, 122, 200)
        seen_payload = bytes(
            1 if candidate in vocabulary else 0 for candidate in range(256)
        )
        token_ids = bytes((0, 1, 2, 3, 4))
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "token-id-to-character.bf"
            tape = TapeAllocator()
            output = tape.allocate("output", 1, "byte", "test")
            token_id = tape.allocate("token_id", 1, "u8", "test")
            tokenizer_seen = tape.allocate(
                "tokenizer_seen", 256, "presence bytes", "test"
            )
            scratch = tape.allocate(
                "arith_scratch", 64, "typed scratch", "test"
            )
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                for cell in range(tokenizer_seen.start, tokenizer_seen.end):
                    builder.move_to(cell)
                    builder.emit(",")
                operations = BFOperations(
                    builder,
                    LinearScratchPool(scratch.start, scratch.length),
                )
                for _ in token_ids:
                    builder.move_to(token_id.start)
                    builder.emit(",")
                    emit_token_id_to_character(
                        builder,
                        operations,
                        token_id.start,
                        tokenizer_seen,
                        output.start,
                    )
                    builder.move_to(output.start)
                    builder.emit(".")
                builder.write(program)
            finally:
                builder.close()

            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                input=seen_payload + token_ids,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIsNotNone(STATS.fullmatch(completed.stderr))
            self.assertEqual(completed.stdout, bytes((*vocabulary, 0)))
            print(
                f"TRAIN_SAMPLE_TOKENIZER_OP "
                f"program_bytes={program.stat().st_size} "
                f"output_bytes={len(completed.stdout)} "
                f"{completed.stderr.decode('ascii').strip()}"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    arguments, unittest_arguments = parser.parse_known_args()
    global RUNNER
    RUNNER = str(Path(arguments.runner).resolve())
    program = unittest.main(
        argv=[sys.argv[0], *unittest_arguments], exit=False
    )
    return 0 if program.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
