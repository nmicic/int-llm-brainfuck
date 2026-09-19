#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exact small Brainfuck gate for runtime BFT1 loss records."""

from __future__ import annotations

import argparse
import io
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from bfgen import BrainfuckBuilder  # noqa: E402
from bfops import BFOperations, LinearScratchPool  # noqa: E402
from layout import TapeAllocator  # noqa: E402
from train_stream import (  # noqa: E402
    BFT1_MAGIC,
    F12_CHECKPOINT_RECORD,
    POST_CHECKPOINT_PREAMBLE,
    TRAINING_PREAMBLE,
    WIDE_CHECKPOINT_RECORD,
    emit_checkpoint_header,
    emit_constant_transcript_record,
    emit_loss_record,
    emit_sample_record,
    emit_stream_end,
    emit_stream_magic,
)
from tools import split_training_stream  # noqa: E402


FP_ONE = 1 << 48
RUNNER = ""
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def format_loss(value: int) -> str:
    negative = value < 0
    magnitude = -value if negative else value
    scaled, remainder = divmod(magnitude * 10_000, FP_ONE)
    half = FP_ONE >> 1
    if remainder > half or (remainder == half and scaled & 1):
        scaled += 1
    text = f"{scaled // 10_000}.{scaled % 10_000:04d}"
    return f"-{text}" if negative else text


def record(payload: bytes) -> bytes:
    return bytes((1,)) + struct.pack("<I", len(payload)) + payload


class TrainingStreamOperationTests(unittest.TestCase):
    def test_bf_stream_is_accepted_by_strict_splitter(self) -> None:
        reference_lines = (
            ROOT / "reference/expected_train_output.txt"
        ).read_bytes().splitlines(keepends=True)
        self.assertEqual(TRAINING_PREAMBLE, b"".join(reference_lines[:5]))
        self.assertEqual(
            POST_CHECKPOINT_PREAMBLE, b"".join(reference_lines[5005:5008])
        )
        pre = TRAINING_PREAMBLE + b"step 5000 / 5000 | loss 1.2345\n"
        post = POST_CHECKPOINT_PREAMBLE
        checkpoint = bytes(115_576)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            program = root / "complete-stream.bf"
            tape = TapeAllocator()
            output = tape.allocate("output", 1, "byte", "test")
            length = tape.allocate("length", 4, "u32", "test")
            scratch = tape.allocate(
                "arith_scratch", 64, "typed scratch", "test"
            )
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                operations = BFOperations(
                    builder,
                    LinearScratchPool(scratch.start, scratch.length),
                )
                length_word = list(range(length.start, length.end))
                emit_stream_magic(builder, output.start)
                emit_constant_transcript_record(
                    builder, operations, pre, length_word, output.start
                )
                for record_type in (
                    WIDE_CHECKPOINT_RECORD,
                    F12_CHECKPOINT_RECORD,
                ):
                    emit_checkpoint_header(
                        builder,
                        operations,
                        record_type,
                        length_word,
                        output.start,
                    )
                    builder.print_constant(checkpoint, output.start)
                emit_constant_transcript_record(
                    builder, operations, post, length_word, output.start
                )
                emit_stream_end(builder, output.start)
                builder.write(program)
            finally:
                builder.close()
            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIsNotNone(STATS.fullmatch(completed.stderr))
            transcript = root / "transcript.txt"
            wide = root / "wide.mgw"
            f12 = root / "f12.mgw"
            result = split_training_stream.split(
                io.BytesIO(completed.stdout), transcript, wide, f12
            )
            self.assertEqual(transcript.read_bytes(), pre + post)
            self.assertEqual(wide.read_bytes(), checkpoint)
            self.assertEqual(f12.read_bytes(), checkpoint)
            self.assertEqual(result.transcript_bytes, len(pre + post))
            self.assertEqual(result.transcript_chunks, 2)
            print(
                f"TRAIN_STREAM_SPLIT program_bytes={program.stat().st_size} "
                f"stream_bytes={len(completed.stdout)} "
                f"transcript_chunks={result.transcript_chunks} "
                f"{completed.stderr.decode('ascii').strip()}"
            )

    def test_checkpoint_headers_pin_type_and_length(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "checkpoint-headers.bf"
            tape = TapeAllocator()
            output = tape.allocate("output", 1, "byte", "test")
            length = tape.allocate("length", 4, "u32", "test")
            scratch = tape.allocate(
                "arith_scratch", 64, "typed scratch", "test"
            )
            tape.validate()
            builder = BrainfuckBuilder()
            operations = BFOperations(
                builder,
                LinearScratchPool(scratch.start, scratch.length),
            )
            emit_stream_magic(builder, output.start)
            for record_type in (
                WIDE_CHECKPOINT_RECORD,
                F12_CHECKPOINT_RECORD,
            ):
                emit_checkpoint_header(
                    builder,
                    operations,
                    record_type,
                    list(range(length.start, length.end)),
                    output.start,
                )
            emit_stream_end(builder, output.start)
            builder.write(program)
            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            expected = BFT1_MAGIC + b"".join(
                bytes((record_type,)) + struct.pack("<I", 115_576)
                for record_type in (
                    WIDE_CHECKPOINT_RECORD,
                    F12_CHECKPOINT_RECORD,
                )
            ) + bytes((255, 0, 0, 0, 0))
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIsNotNone(STATS.fullmatch(completed.stderr))
            self.assertEqual(completed.stdout, expected)

    def test_runtime_loss_record_lengths_and_text(self) -> None:
        cases = (
            (1, 917_212_313_132_735),
            (10, -(3 * FP_ONE + (FP_ONE // 20_000))),
            (5_000, 643_470_880_369_209),
        )
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "loss-records.bf"
            tape = TapeAllocator()
            output = tape.allocate("output", 1, "byte", "test")
            step = tape.allocate("step", 8, "u64", "test")
            loss = tape.allocate("loss", 8, "Q16.48", "test")
            step_length = tape.allocate("step_length", 1, "u8", "test")
            step_digits = tape.allocate("step_digits", 20, "ASCII", "test")
            loss_length = tape.allocate("loss_length", 1, "u8", "test")
            loss_text = tape.allocate("loss_text", 11, "ASCII", "test")
            record_length = tape.allocate("record_length", 4, "u32", "test")
            scratch = tape.allocate(
                "arith_scratch", 4_096, "typed scratch", "test"
            )
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                emit_stream_magic(builder, output.start)
                operations = BFOperations(
                    builder,
                    LinearScratchPool(scratch.start, scratch.length),
                )
                step_word = list(range(step.start, step.end))
                loss_word = list(range(loss.start, loss.end))
                for _ in cases:
                    for region in (step, loss):
                        for cell in range(region.start, region.end):
                            builder.move_to(cell)
                            builder.emit(",")
                    emit_loss_record(
                        builder,
                        operations,
                        step_word,
                        loss_word,
                        output.start,
                        step_length.start,
                        list(range(step_digits.start, step_digits.end)),
                        loss_length.start,
                        list(range(loss_text.start, loss_text.end)),
                        list(range(record_length.start, record_length.end)),
                    )
                emit_stream_end(builder, output.start)
                builder.write(program)
            finally:
                builder.close()

            runner_input = b"".join(
                struct.pack("<Qq", step_value, loss_value)
                for step_value, loss_value in cases
            )
            expected = BFT1_MAGIC + b"".join(
                record(
                    f"step {step_value:4d} / 5000 | loss "
                    f"{format_loss(loss_value)}\n".encode("ascii")
                )
                for step_value, loss_value in cases
            ) + bytes((255, 0, 0, 0, 0))
            canonical_first_loss = (
                ROOT / "reference/expected_train_output.txt"
            ).read_bytes().splitlines(keepends=True)[5]
            self.assertEqual(
                canonical_first_loss,
                b"step    1 / 5000 | loss 3.2586\n",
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
            self.assertEqual(completed.stdout, expected)
            print(
                f"TRAIN_STREAM_OP program_bytes={program.stat().st_size} "
                f"output_bytes={len(completed.stdout)} "
                f"{completed.stderr.decode('ascii').strip()}"
            )

    def test_runtime_sample_record_lengths_and_text(self) -> None:
        cases = (
            (1, b"kayla"),
            (9, b""),
            (10, b"kelel"),
            (20, b"karin"),
        )
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "sample-records.bf"
            tape = TapeAllocator()
            output = tape.allocate("output", 1, "byte", "test")
            sample_index = tape.allocate("sample_index", 8, "u64", "test")
            name_length = tape.allocate("name_length", 1, "u8", "test")
            name = tape.allocate("name", 8, "bytes", "test")
            index_length = tape.allocate("index_length", 1, "u8", "test")
            index_digits = tape.allocate("index_digits", 20, "ASCII", "test")
            record_length = tape.allocate("record_length", 4, "u32", "test")
            scratch = tape.allocate(
                "arith_scratch", 4_096, "typed scratch", "test"
            )
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                emit_stream_magic(builder, output.start)
                operations = BFOperations(
                    builder,
                    LinearScratchPool(scratch.start, scratch.length),
                )
                for _ in cases:
                    for region in (sample_index, name_length, name):
                        for cell in range(region.start, region.end):
                            builder.move_to(cell)
                            builder.emit(",")
                    emit_sample_record(
                        builder,
                        operations,
                        list(range(sample_index.start, sample_index.end)),
                        name_length.start,
                        list(range(name.start, name.end)),
                        output.start,
                        index_length.start,
                        list(range(index_digits.start, index_digits.end)),
                        list(range(record_length.start, record_length.end)),
                    )
                emit_stream_end(builder, output.start)
                builder.write(program)
            finally:
                builder.close()

            runner_input = b"".join(
                struct.pack("<Q", index)
                + bytes((len(name_bytes),))
                + name_bytes.ljust(8, b"\0")
                for index, name_bytes in cases
            )
            expected = BFT1_MAGIC + b"".join(
                record(f"sample {index:2d}: ".encode("ascii") + name_bytes + b"\n")
                for index, name_bytes in cases
            ) + bytes((255, 0, 0, 0, 0))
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
                f"TRAIN_SAMPLE_STREAM_OP "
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
