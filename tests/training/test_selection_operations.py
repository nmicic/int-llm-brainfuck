#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exact small Brainfuck gates for runtime shuffled-document selection."""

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

from bfgen import BrainfuckBuilder  # noqa: E402
from bfops import BFOperations, LinearScratchPool  # noqa: E402
from layout import TapeAllocator  # noqa: E402
from train_select import (  # noqa: E402
    SELECT_LANES,
    SelectionWorkspace,
    emit_select_document,
)


RUNNER = ""
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def expected_record(document: bytes, vocabulary: list[int]) -> bytes:
    bos = len(vocabulary)
    token_ids = [bos, *(vocabulary.index(byte) for byte in document), bos]
    positions = min(8, len(document) + 1)
    token_ids = token_ids[: positions + 1]
    return bytes((positions, *token_ids)).ljust(10, b"\0")


class TrainingSelectionOperationTests(unittest.TestCase):
    def assert_selection(self, payload: bytes, targets: tuple[int, ...]) -> None:
        documents = payload.split(b"\n")
        if not documents or any(not document for document in documents):
            raise ValueError("selection test input must have nonempty records")
        vocabulary = sorted(set(b"".join(documents)))
        if not vocabulary or len(vocabulary) >= 256:
            raise ValueError("selection test vocabulary differs")
        if any(not 0 <= target < len(documents) for target in targets):
            raise ValueError("selection target is out of range")
        seen = bytearray(256)
        for byte in vocabulary:
            seen[byte] = 1

        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "selection.bf"
            tape = TapeAllocator()
            output = tape.allocate("output", 1, "byte", "test")
            tokenizer_seen = tape.allocate(
                "tokenizer_seen", 256, "presence bytes", "test"
            )
            bos = tape.allocate("bos", 1, "u8", "test")
            target_region = tape.allocate(
                "targets", 2 * len(targets), "u16 indices", "test"
            )
            raw = tape.allocate(
                "raw", len(payload) + 1, "input plus EOF", "test"
            )
            results = [
                (
                    tape.allocate(f"selected_{index}", 1, "boolean", "test"),
                    tape.allocate(f"positions_{index}", 1, "u8", "test"),
                    tape.allocate(f"tokens_{index}", 9, "token ids", "test"),
                )
                for index in range(len(targets))
            ]
            fixed_scratch = tape.allocate(
                "fixed_scratch", 4_096, "typed scratch", "test"
            )
            lane_length = len(payload) + 1
            traveling = tape.allocate(
                "selection_traveling",
                SELECT_LANES * lane_length,
                "sixteen traveling lanes",
                "test",
            )
            tape.validate()
            workspace = SelectionWorkspace(traveling, len(payload))

            builder = BrainfuckBuilder(streaming=True)
            try:
                for region in (tokenizer_seen, bos, target_region):
                    for cell in range(region.start, region.end):
                        builder.move_to(cell)
                        builder.emit(",")
                for offset in range(len(payload)):
                    builder.move_to(raw.start + offset)
                    builder.emit(",")
                operations = BFOperations(
                    builder,
                    LinearScratchPool(
                        fixed_scratch.start, fixed_scratch.length
                    ),
                )
                selected_flags = []
                for index, (selected, positions, tokens) in enumerate(results):
                    target = [
                        target_region.start + 2 * index,
                        target_region.start + 2 * index + 1,
                    ]
                    selected_flags.append(
                        emit_select_document(
                            builder,
                            operations,
                            raw,
                            target,
                            tokenizer_seen,
                            bos.start,
                            selected.start,
                            positions.start,
                            tokens,
                            workspace,
                        )
                    )
                builder.print_constant(b"BFSL", output.start)
                for returned, (selected, positions, tokens) in zip(
                    selected_flags, results, strict=True
                ):
                    self.assertEqual(returned, selected.start)
                    builder.move_to(selected.start)
                    builder.emit(".")
                    builder.move_to(positions.start)
                    builder.emit(".")
                    for cell in range(tokens.start, tokens.end):
                        builder.move_to(cell)
                        builder.emit(".")
                builder.write(program)
            finally:
                builder.close()

            runner_input = (
                bytes(seen)
                + bytes((len(vocabulary),))
                + b"".join(struct.pack("<H", target) for target in targets)
                + payload
            )
            expected = b"BFSL" + b"".join(
                b"\x01" + expected_record(documents[target], vocabulary)
                for target in targets
            )
            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                input=runner_input,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIsNotNone(STATS.fullmatch(completed.stderr))
            if completed.stdout != expected:
                print(f"actual_hex={completed.stdout.hex()}")
                print(f"expected_hex={expected.hex()}")
            self.assertEqual(completed.stdout, expected)
            print(
                f"TRAIN_SELECTION_OP documents={len(documents)} "
                f"targets={','.join(map(str, targets))} "
                f"program_bytes={program.stat().st_size} "
                f"{completed.stderr.decode('ascii').strip()}"
            )

    def test_first_middle_and_unterminated_final_document(self) -> None:
        self.assert_selection(b"ada\nkayla\nzoe", (0, 1, 2))

    def test_block_cap_uses_first_eight_characters(self) -> None:
        self.assert_selection(b"abcdefghijk\nxy", (0, 1))

    def test_u16_borrow_path_and_final_document(self) -> None:
        self.assert_selection(b"a\n" * 256 + b"z", (256,))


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
