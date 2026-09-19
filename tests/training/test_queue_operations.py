#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exact Brainfuck gates for fixed-address preprocessing queues."""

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
from layout import TapeAllocator  # noqa: E402
from train_queue import emit_shift_left, emit_shift_right  # noqa: E402


RUNNER = ""
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


class TrainingQueueOperationTests(unittest.TestCase):
    def test_single_record_stop_after_one_queue(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "queue-single.bf"
            tape = TapeAllocator()
            staging = tape.allocate("staging", 3, "record", "test")
            queue = tape.allocate("queue", 3, "one record", "test")
            output = tape.allocate("output", 3, "record", "test")
            tape.validate()
            builder = BrainfuckBuilder()
            for cell in range(staging.start, staging.end):
                builder.move_to(cell)
                builder.emit(",")
            emit_shift_right(builder, queue, 3)
            for offset in range(3):
                builder.move_byte(staging.start + offset, queue.start + offset)
            for offset in range(3):
                builder.move_byte(queue.start + offset, output.start + offset)
            emit_shift_right(builder, queue, 3)
            for region in (output, queue):
                for cell in range(region.start, region.end):
                    builder.move_to(cell)
                    builder.emit(".")
            builder.write(program)
            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                input=b"one",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIsNotNone(STATS.fullmatch(completed.stderr))
            self.assertEqual(completed.stdout, b"one\0\0\0")

    def test_left_and_right_overlap_order(self) -> None:
        initial = bytes(range(1, 16))
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "queue-shifts.bf"
            tape = TapeAllocator()
            queue = tape.allocate("queue", 15, "five 3-byte records", "test")
            tape.validate()
            builder = BrainfuckBuilder()
            for cell in range(queue.start, queue.end):
                builder.move_to(cell)
                builder.emit(",")
            emit_shift_left(builder, queue, 3)
            for cell in range(queue.start, queue.end):
                builder.move_to(cell)
                builder.emit(".")
            emit_shift_right(builder, queue, 3)
            for cell in range(queue.start, queue.end):
                builder.move_to(cell)
                builder.emit(".")
            builder.write(program)
            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                input=initial,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            after_left = initial[3:] + bytes(3)
            after_right = bytes(3) + after_left[:-3]
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIsNotNone(STATS.fullmatch(completed.stderr))
            self.assertEqual(completed.stdout, after_left + after_right)

    def test_runtime_prepend_then_consume_oldest(self) -> None:
        inserted = (b"abc", b"DEF", b"123")
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "queue-runtime.bf"
            tape = TapeAllocator()
            control = tape.allocate("control", 1, "counter", "test")
            staging = tape.allocate("staging", 3, "record", "test")
            queue = tape.allocate("queue", 9, "three 3-byte records", "test")
            tape.validate()
            builder = BrainfuckBuilder()
            builder.set_byte(control.start, len(inserted))
            builder.move_to(control.start)
            builder.emit("[")
            builder.emit("-")
            for cell in range(staging.start, staging.end):
                builder.move_to(cell)
                builder.emit(",")
            emit_shift_right(builder, queue, 3)
            for offset in range(3):
                builder.move_byte(staging.start + offset, queue.start + offset)
            builder.move_to(control.start)
            builder.emit("]")

            builder.set_byte(control.start, len(inserted))
            builder.move_to(control.start)
            builder.emit("[")
            builder.emit("-")
            for cell in range(queue.end - 3, queue.end):
                builder.move_to(cell)
                builder.emit(".")
            emit_shift_right(builder, queue, 3)
            builder.move_to(control.start)
            builder.emit("]")
            builder.write(program)

            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                input=b"".join(inserted),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIsNotNone(STATS.fullmatch(completed.stderr))
            self.assertEqual(completed.stdout, b"".join(inserted))
            print(
                f"TRAIN_QUEUE_OP program_bytes={program.stat().st_size} "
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
