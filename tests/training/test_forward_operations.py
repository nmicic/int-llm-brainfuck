#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Small exact gates for reusable Brainfuck training-forward operations."""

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
from layout import TapeAllocator  # noqa: E402
from modelops import ModelOperations, SamplingWorkspace  # noqa: E402
from train_forward import (  # noqa: E402
    TrainingForwardOperations,
    WideMatrixWorkspace,
)


FP_ONE = 1 << 48
MASK64 = (1 << 64) - 1
RUNNER = ""
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def signed64(value: int) -> int:
    value &= MASK64
    return value - (1 << 64) if value & (1 << 63) else value


def fp_mul(left: int, right: int) -> int:
    return signed64((left * right) >> 48)


def matrix_vector(
    source: list[int],
    weights: list[int],
    nout: int,
) -> list[int]:
    output = []
    for row in range(nout):
        total = 0
        for column, value in enumerate(source):
            total = signed64(
                total + fp_mul(weights[row * len(source) + column], value)
            )
        output.append(total)
    return output


def words(start: int, count: int) -> list[list[int]]:
    return [list(range(start + 8 * index, start + 8 * (index + 1))) for index in range(count)]


def emit_read(builder: BrainfuckBuilder, start: int, length: int) -> None:
    for cell in range(start, start + length):
        builder.move_to(cell)
        builder.emit(",")


def emit_words(builder: BrainfuckBuilder, values: list[list[int]]) -> None:
    for word in values:
        for cell in word:
            builder.move_to(cell)
            builder.emit(".")


def run_program(program: Path, payload: bytes, timeout: int = 120) -> bytes:
    completed = subprocess.run(
        (RUNNER, "--stats", str(program)),
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stderr.decode("utf-8", "replace"))
    if STATS.fullmatch(completed.stderr) is None:
        raise AssertionError(f"invalid runner statistics: {completed.stderr!r}")
    print(
        f"FORWARD_OP_CASE program_bytes={program.stat().st_size} "
        f"{completed.stderr.decode('ascii').strip()}"
    )
    return completed.stdout


class TrainingForwardOperationTests(unittest.TestCase):
    def test_maximum_forward_row_copy_width(self) -> None:
        row_bytes = 128 * 8
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "row-copy-1024.bf"
            tape = TapeAllocator()
            source = tape.allocate("source", row_bytes, "128 Q16.48", "test")
            destination = tape.allocate(
                "destination", row_bytes, "128 Q16.48", "test"
            )
            tape.allocate(
                "row_copy_controls", row_bytes + 1, "copy markers", "test"
            )
            tape.allocate(
                "row_copy_temporary", row_bytes + 1, "copy temporary", "test"
            )
            tape.allocate("arith_scratch", 512, "typed scratch", "test")
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                emit_read(builder, source.start, source.length)
                operations = TrainingForwardOperations(builder, tape)
                operations.copy_bytes_traveling(
                    source.start,
                    destination.start,
                    row_bytes,
                )
                for cell in range(destination.start, destination.end):
                    builder.move_to(cell)
                    builder.emit(".")
                builder.write(program)
            finally:
                builder.close()

            payload = bytes(index & 0xFF for index in range(row_bytes))
            self.assertEqual(run_program(program, payload), payload)

    def test_runtime_word_selection_and_row_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "select-store.bf"
            tape = TapeAllocator()
            selector = tape.allocate("selector", 1, "u8", "test")
            source = tape.allocate("source", 3 * 8, "3 Q16.48", "test")
            selected = tape.allocate("selected", 8, "Q16.48", "test")
            destination = tape.allocate(
                "destination", 3 * 8, "3 Q16.48", "test"
            )
            tape.allocate(
                "row_copy_controls", 9, "copy markers", "test"
            )
            tape.allocate(
                "row_copy_temporary", 9, "copy temporary", "test"
            )
            tape.allocate("arith_scratch", 512, "typed scratch", "test")
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                emit_read(builder, selector.start, selector.length)
                emit_read(builder, source.start, source.length)
                operations = TrainingForwardOperations(builder, tape)
                source_words = words(source.start, 3)
                selected_word = words(selected.start, 1)[0]
                destination_words = words(destination.start, 3)
                operations.select_word(
                    selector.start,
                    source_words,
                    selected_word,
                )
                operations.store_row(
                    selector.start,
                    [selected_word],
                    3,
                    destination_words,
                )
                emit_words(builder, [selected_word, *destination_words])
                builder.write(program)
            finally:
                builder.close()

            values = (-7, 0x0123456789ABCDEF, 99)
            payload = bytes((1,)) + b"".join(
                struct.pack("<q", value) for value in values
            )
            expected = struct.pack("<q", values[1]) + (
                b"\0" * 8
                + struct.pack("<q", values[1])
                + b"\0" * 8
            )
            self.assertEqual(run_program(program, payload), expected)

    def test_wide_matrix_vector_product(self) -> None:
        nin = 3
        nout = 2
        source_values = [FP_ONE // 2, -2 * FP_ONE, 5 * FP_ONE // 4]
        weight_values = [
            FP_ONE,
            FP_ONE // 2,
            -FP_ONE,
            -FP_ONE // 4,
            3 * FP_ONE // 2,
            FP_ONE // 8,
        ]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "wide-linear.bf"
            tape = TapeAllocator()
            source = tape.allocate("source", nin * 8, "Q16.48 vector", "test")
            weights = tape.allocate(
                "weights", nout * nin * 8, "Q16.48 matrix", "test"
            )
            output = tape.allocate("output", nout * 8, "Q16.48 vector", "test")
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            row_stride = 8 * nin
            lane_length = row_stride + 8
            lane_count = 160
            control_length = row_stride * nout + 1
            outer = tape.allocate(
                "wide_outer_controls", control_length, "markers", "test"
            )
            inner = tape.allocate(
                "wide_inner_controls", control_length, "markers", "test"
            )
            scratch = tape.allocate(
                "wide_scratch",
                lane_count * lane_length + row_stride * (nout + 1),
                "strided scratch",
                "test",
            )
            row_outputs = tape.allocate(
                "wide_row_outputs",
                row_stride * nout + 8,
                "Q16.48 row results",
                "test",
            )
            tape.validate()
            workspace = WideMatrixWorkspace(
                outer,
                inner,
                scratch,
                row_outputs,
                nin,
                nout,
                lane_count,
            )
            builder = BrainfuckBuilder(streaming=True)
            try:
                emit_read(builder, source.start, source.length)
                emit_read(builder, weights.start, weights.length)
                operations = TrainingForwardOperations(builder, tape)
                output_words = words(output.start, nout)
                operations.wide_linear(
                    words(source.start, nin),
                    words(weights.start, nout * nin),
                    nout,
                    nin,
                    output_words,
                    workspace,
                )
                emit_words(builder, output_words)
                builder.write(program)
            finally:
                builder.close()

            payload = b"".join(
                struct.pack("<q", value)
                for value in (*source_values, *weight_values)
            )
            expected = b"".join(
                struct.pack("<q", value)
                for value in matrix_vector(source_values, weight_values, nout)
            )
            self.assertEqual(run_program(program, payload), expected)

    def test_rmsnorm_retains_exact_backward_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "rms-state.bf"
            tape = TapeAllocator()
            source = tape.allocate("source", 32 * 8, "32 Q16.48", "test")
            output = tape.allocate("output", 32 * 8, "32 Q16.48", "test")
            scale = tape.allocate("scale", 8, "Q16.48", "test")
            mean_epsilon = tape.allocate(
                "mean_epsilon", 8, "Q16.48", "test"
            )
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            lane_length = 32 * 8 + 8
            lane_count = 192
            controls = tape.allocate(
                "rms_controls", lane_length, "markers", "test"
            )
            lanes = tape.allocate(
                "rms_lanes",
                lane_count * lane_length,
                "strided scratch",
                "test",
            )
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                operations = TrainingForwardOperations(builder, tape)
                source_words = words(source.start, 32)
                output_words = words(output.start, 32)
                for word in source_words:
                    operations.ops.set_word(word, FP_ONE)
                ModelOperations(builder, tape).rmsnorm(
                    source_words,
                    output_words,
                    controls,
                    lanes,
                    lane_length,
                    lane_count,
                    scale_output=words(scale.start, 1)[0],
                    mean_epsilon_output=words(mean_epsilon.start, 1)[0],
                )
                emit_words(
                    builder,
                    [
                        *output_words,
                        words(scale.start, 1)[0],
                        words(mean_epsilon.start, 1)[0],
                    ],
                )
                builder.write(program)
            finally:
                builder.close()

            actual = run_program(program, b"")
            values = [value[0] for value in struct.iter_unpack("<q", actual)]
            self.assertEqual(len(values), 34)
            self.assertNotEqual(values[32], 0)
            self.assertEqual(values[:32], [values[32]] * 32)
            self.assertEqual(values[33], FP_ONE + FP_ONE // 100_000)

    def test_zero_logits_softmax_and_runtime_average(self) -> None:
        count = 3
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "softmax-average.bf"
            tape = TapeAllocator()
            logits = tape.allocate("logits", count * 8, "Q16.48", "test")
            probabilities = tape.allocate(
                "probabilities", count * 8, "Q16.48", "test"
            )
            total_loss = tape.allocate("total_loss", 8, "Q16.48", "test")
            sequence_length = tape.allocate("sequence_length", 1, "u8", "test")
            average = tape.allocate("average", 8, "Q16.48", "test")
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            lane_length = count * 8 + 8
            lane_count = 384
            controls = tape.allocate(
                "softmax_controls", lane_length, "markers", "test"
            )
            lanes = tape.allocate(
                "softmax_lanes",
                lane_count * lane_length,
                "strided scratch",
                "test",
            )
            tape.validate()
            workspace = SamplingWorkspace(
                controls,
                lanes,
                lane_count,
                lane_length,
            )
            builder = BrainfuckBuilder(streaming=True)
            try:
                operations = TrainingForwardOperations(builder, tape)
                probability_words = words(probabilities.start, count)
                operations.softmax(
                    words(logits.start, count),
                    probability_words,
                    workspace,
                )
                operations.ops.set_word(
                    words(total_loss.start, 1)[0],
                    6 * FP_ONE,
                )
                builder.set_byte(sequence_length.start, 3)
                operations.average_loss(
                    words(total_loss.start, 1)[0],
                    sequence_length.start,
                    words(average.start, 1)[0],
                )
                emit_words(
                    builder,
                    [*probability_words, words(average.start, 1)[0]],
                )
                builder.write(program)
            finally:
                builder.close()

            probability = FP_ONE // count
            expected = b"".join(
                struct.pack("<q", value)
                for value in (probability, probability, probability, 2 * FP_ONE)
            )
            self.assertEqual(run_program(program, b""), expected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    arguments, unittest_arguments = parser.parse_known_args()
    global RUNNER
    RUNNER = str(Path(arguments.runner).resolve())
    program = unittest.main(
        argv=[sys.argv[0], *unittest_arguments],
        exit=False,
    )
    return 0 if program.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
