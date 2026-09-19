#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exact BF composition gate for selector, order queue, and token queue."""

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
from train_preprocess import (  # noqa: E402
    PreprocessWorkspace,
    TOKEN_RECORD_BYTES,
    emit_pop_record,
    emit_preprocess_records,
)
from train_select import SELECT_LANES, SelectionWorkspace  # noqa: E402


RUNNER = ""
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def token_record(document: bytes, vocabulary: list[int]) -> bytes:
    bos = len(vocabulary)
    token_ids = [bos, *(vocabulary.index(byte) for byte in document), bos]
    positions = min(8, len(document) + 1)
    token_ids = token_ids[: positions + 1]
    return bytes((positions, *token_ids)).ljust(TOKEN_RECORD_BYTES, b"\0")


class TrainingPreprocessOperationTests(unittest.TestCase):
    def test_runtime_selector_builds_and_consumes_reversed_queue(self) -> None:
        payload = b"ada\nkayla\nzoe"
        documents = payload.split(b"\n")
        order_values = (2, 0, 1)
        vocabulary = sorted(set(b"".join(documents)))
        seen = bytearray(256)
        for byte in vocabulary:
            seen[byte] = 1
        ordered_records = tuple(
            token_record(documents[index], vocabulary) for index in order_values
        )

        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "preprocess-loop.bf"
            tape = TapeAllocator()
            output = tape.allocate("output", 1, "byte", "test")
            tokenizer_seen = tape.allocate(
                "tokenizer_seen", 256, "presence bytes", "test"
            )
            bos = tape.allocate("bos", 1, "u8", "test")
            order = tape.allocate(
                "order", 2 * len(order_values), "u16 queue", "test"
            )
            raw = tape.allocate(
                "raw", len(payload) + 1, "input plus EOF", "test"
            )
            records = tape.allocate(
                "records",
                TOKEN_RECORD_BYTES * len(order_values),
                "token queue",
                "test",
            )
            selected = tape.allocate("selected", 1, "boolean", "test")
            staging_positions = tape.allocate(
                "staging_positions", 1, "u8", "test"
            )
            staging_tokens = tape.allocate(
                "staging_tokens", 9, "token ids", "test"
            )
            remaining = tape.allocate("remaining", 2, "u16", "test")
            following = tape.allocate("following", 2, "u16", "test")
            one = tape.allocate("one", 2, "u16", "test")
            run = tape.allocate("run", 1, "boolean", "test")
            invalid = tape.allocate("invalid", 1, "boolean", "test")
            all_valid = tape.allocate("all_valid", 1, "boolean", "test")
            popped_positions = tape.allocate(
                "popped_positions", 1, "u8", "test"
            )
            popped_tokens = tape.allocate(
                "popped_tokens", 9, "token ids", "test"
            )
            pop_control = tape.allocate("pop_control", 1, "counter", "test")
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

            builder = BrainfuckBuilder(streaming=True)
            try:
                for region in (tokenizer_seen, bos, order):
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
                workspace = PreprocessWorkspace(
                    selected,
                    staging_positions,
                    staging_tokens,
                    remaining,
                    following,
                    one,
                    run,
                    invalid,
                    all_valid,
                )
                valid = emit_preprocess_records(
                    builder,
                    operations,
                    raw,
                    order,
                    tokenizer_seen,
                    bos.start,
                    records,
                    SelectionWorkspace(traveling, len(payload)),
                    workspace,
                    len(order_values),
                )
                builder.print_constant(b"BFPQ", output.start)
                builder.move_to(valid)
                builder.emit(".")
                for cell in range(records.start, records.end):
                    builder.move_to(cell)
                    builder.emit(".")

                builder.set_byte(pop_control.start, len(order_values))
                builder.move_to(pop_control.start)
                builder.emit("[")
                builder.emit("-")
                emit_pop_record(
                    builder,
                    records,
                    popped_positions.start,
                    popped_tokens,
                )
                builder.move_to(popped_positions.start)
                builder.emit(".")
                for cell in range(popped_tokens.start, popped_tokens.end):
                    builder.move_to(cell)
                    builder.emit(".")
                builder.move_to(pop_control.start)
                builder.emit("]")
                builder.write(program)
            finally:
                builder.close()

            runner_input = (
                bytes(seen)
                + bytes((len(vocabulary),))
                + b"".join(struct.pack("<H", value) for value in order_values)
                + payload
            )
            expected_queue = b"".join(reversed(ordered_records))
            expected = b"BFPQ\x01" + expected_queue + b"".join(ordered_records)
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
            self.assertEqual(completed.stdout, expected)
            print(
                f"TRAIN_PREPROCESS_OP program_bytes={program.stat().st_size} "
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
