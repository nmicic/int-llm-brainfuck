#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Small exact gates for reusable Brainfuck training-backward operations."""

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
from layout import Region, TapeAllocator  # noqa: E402
from modelops import DynamicAttentionWorkspace, SamplingWorkspace  # noqa: E402
from train_backward import TrainingBackwardOperations  # noqa: E402
from train_forward import WideMatrixWorkspace  # noqa: E402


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


def words(start: int, count: int) -> list[list[int]]:
    return [
        list(range(start + 8 * index, start + 8 * (index + 1)))
        for index in range(count)
    ]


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
        f"BACKWARD_OP_CASE program_bytes={program.stat().st_size} "
        f"{completed.stderr.decode('ascii').strip()}"
    )
    return completed.stdout


def allocate_workspace(
    tape: TapeAllocator,
    nin: int,
    max_nout: int,
    lane_count: int = 160,
) -> WideMatrixWorkspace:
    row_stride = 8 * nin
    lane_length = row_stride + 8
    control_length = row_stride * max_nout + 1
    outer = tape.allocate("wide_outer", control_length, "markers", "test")
    inner = tape.allocate("wide_inner", control_length, "markers", "test")
    scratch = tape.allocate(
        "wide_scratch",
        lane_count * lane_length + row_stride * (max_nout + 1),
        "strided scratch",
        "test",
    )
    row_outputs = tape.allocate(
        "wide_outputs",
        row_stride * max_nout + 8,
        "unused compatible output region",
        "test",
    )
    return WideMatrixWorkspace(
        outer,
        inner,
        scratch,
        row_outputs,
        nin,
        max_nout,
        lane_count,
    )


def allocate_attention_workspace(
    tape: TapeAllocator,
    lane_count: int = 512,
) -> tuple[DynamicAttentionWorkspace, Region]:
    head_stride = 64
    sequence_stride = 256
    lane_length = 264
    combined_span = 8 * sequence_stride + head_stride
    head_controls = tape.allocate(
        "attention_head_controls", 4 * head_stride + 1, "markers", "test"
    )
    sequence_controls = tape.allocate(
        "attention_sequence_controls", combined_span, "markers", "test"
    )
    inner_controls = tape.allocate(
        "attention_inner_controls", combined_span, "markers", "test"
    )
    active_flags = tape.allocate(
        "attention_active_flags", combined_span, "booleans", "test"
    )
    q_replica = tape.allocate(
        "attention_q_replica",
        combined_span + sequence_stride,
        "traveling Q words",
        "test",
    )
    scores = tape.allocate(
        "attention_scores", combined_span, "Q16.48", "test"
    )
    weights = tape.allocate(
        "attention_weights_workspace", combined_span, "Q16.48", "test"
    )
    scratch = tape.allocate(
        "attention_scratch",
        lane_count * lane_length + combined_span + sequence_stride,
        "strided scratch",
        "test",
    )
    d_al_replicas = tape.allocate(
        "attention_d_al_replicas", combined_span, "Q16.48", "test"
    )
    return (
        DynamicAttentionWorkspace(
            head_controls,
            sequence_controls,
            inner_controls,
            active_flags,
            q_replica,
            scores,
            weights,
            scratch,
            lane_count,
        ),
        d_al_replicas,
    )


class TrainingBackwardOperationTests(unittest.TestCase):
    def test_probability_loss_gradient_matches_canonical_formula(self) -> None:
        count = 27
        target = 19
        inverse_length = FP_ONE // 7
        probability_values = [
            (index + 1) * (FP_ONE // 512) for index in range(count)
        ]
        one_hot_values = [
            FP_ONE if index == target else 0 for index in range(count)
        ]
        initial_output_values = [999 - index for index in range(count)]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "probability-loss-backward.bf"
            tape = TapeAllocator()
            probabilities = tape.allocate(
                "probabilities", count * 8, "Q16.48", "test"
            )
            one_hot = tape.allocate("one_hot", count * 8, "Q16.48", "test")
            inverse = tape.allocate("inverse_length", 8, "Q16.48", "test")
            output = tape.allocate(
                "loss_gradient", count * 8, "Q16.48", "test"
            )
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            lane_length = count * 8 + 8
            controls = tape.allocate(
                "loss_gradient_controls", lane_length, "markers", "test"
            )
            lane_count = 192
            lanes = tape.allocate(
                "loss_gradient_lanes",
                lane_count * lane_length,
                "strided scratch",
                "test",
            )
            workspace = SamplingWorkspace(
                controls,
                lanes,
                lane_count,
                lane_length,
            )
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                for region in (probabilities, one_hot, inverse, output):
                    emit_read(builder, region.start, region.length)
                operations = TrainingBackwardOperations(builder, tape)
                output_words = words(output.start, count)
                operations.probability_loss_gradient(
                    words(probabilities.start, count),
                    words(one_hot.start, count),
                    words(inverse.start, 1)[0],
                    output_words,
                    workspace,
                )
                emit_words(builder, output_words)
                builder.write(program)
            finally:
                builder.close()

            payload = b"".join(
                struct.pack("<q", value)
                for value in (
                    *probability_values,
                    *one_hot_values,
                    inverse_length,
                    *initial_output_values,
                )
            )
            expected = b"".join(
                struct.pack(
                    "<q",
                    fp_mul(
                        signed64(probability - one_hot_value),
                        inverse_length,
                    ),
                )
                for probability, one_hot_value in zip(
                    probability_values,
                    one_hot_values,
                    strict=True,
                )
            )
            self.assertEqual(run_program(program, payload), expected)

    def test_relu_backward_uses_strictly_positive_pre_activation(self) -> None:
        pre_activation_values = [
            -FP_ONE,
            -1,
            0,
            1,
            FP_ONE // 8,
            -(FP_ONE // 8),
            3 * FP_ONE,
            -7,
            11,
        ]
        output_gradient_values = [
            signed64((index - 4) * (FP_ONE // 32))
            for index in range(len(pre_activation_values))
        ]
        initial_input_gradient = [
            1_000 + index for index in range(len(pre_activation_values))
        ]
        count = len(pre_activation_values)
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "relu-backward.bf"
            tape = TapeAllocator()
            pre_activation = tape.allocate(
                "relu_pre_activation", count * 8, "Q16.48", "test"
            )
            output_gradient = tape.allocate(
                "relu_output_gradient", count * 8, "Q16.48", "test"
            )
            input_gradient = tape.allocate(
                "relu_input_gradient", count * 8, "Q16.48", "test"
            )
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            lane_length = count * 8 + 8
            controls = tape.allocate(
                "relu_controls", lane_length, "markers", "test"
            )
            lane_count = 64
            lanes = tape.allocate(
                "relu_lanes",
                lane_count * lane_length,
                "strided scratch",
                "test",
            )
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                for region in (
                    pre_activation,
                    output_gradient,
                    input_gradient,
                ):
                    emit_read(builder, region.start, region.length)
                operations = TrainingBackwardOperations(builder, tape)
                input_gradient_words = words(input_gradient.start, count)
                operations.relu_backward(
                    words(pre_activation.start, count),
                    words(output_gradient.start, count),
                    input_gradient_words,
                    controls,
                    lanes,
                    lane_length,
                    lane_count,
                )
                emit_words(builder, input_gradient_words)
                builder.write(program)
            finally:
                builder.close()

            payload = b"".join(
                struct.pack("<q", value)
                for value in (
                    *pre_activation_values,
                    *output_gradient_values,
                    *initial_input_gradient,
                )
            )
            expected = b"".join(
                struct.pack("<q", gradient if activation > 0 else 0)
                for activation, gradient in zip(
                    pre_activation_values,
                    output_gradient_values,
                    strict=True,
                )
            )
            self.assertEqual(run_program(program, payload), expected)

    def test_attention_backward_matches_canonical_order_and_mask(self) -> None:
        position_value = 1
        scale = 99_516_432_383_215
        output_gradient_values = [
            (head + 1) * (element - 3) * (FP_ONE // 64)
            for head in range(4)
            for element in range(8)
        ]
        query_values = [
            (2 * head + element - 4) * (FP_ONE // 128)
            for head in range(4)
            for element in range(8)
        ]
        key_values = [
            (source + 1) * (head + 1) * (element - 3) * (FP_ONE // 256)
            for source in range(8)
            for head in range(4)
            for element in range(8)
        ]
        value_values = [
            (source + 2) * (head + 1) * (5 - element) * (FP_ONE // 512)
            for source in range(8)
            for head in range(4)
            for element in range(8)
        ]
        attention_weight_values = [
            FP_ONE // 2 if source <= position_value else FP_ONE // 7
            for _head in range(4)
            for source in range(8)
        ]
        initial_key_gradient = [
            signed64((index - 127) * 17) for index in range(256)
        ]
        initial_value_gradient = [
            signed64((127 - index) * 19) for index in range(256)
        ]

        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "attention-backward.bf"
            tape = TapeAllocator()
            position = tape.allocate("position", 1, "u8", "test")
            output_gradient = tape.allocate(
                "attention_output_gradient", 32 * 8, "Q16.48", "test"
            )
            query = tape.allocate("attention_query", 32 * 8, "Q16.48", "test")
            keys = tape.allocate("attention_keys", 256 * 8, "Q16.48", "test")
            values = tape.allocate(
                "attention_values", 256 * 8, "Q16.48", "test"
            )
            attention_weights = tape.allocate(
                "saved_attention_weights", 32 * 8, "Q16.48", "test"
            )
            query_gradient = tape.allocate(
                "attention_query_gradient", 32 * 8, "Q16.48", "test"
            )
            key_gradient = tape.allocate(
                "attention_key_gradient", 256 * 8, "Q16.48", "test"
            )
            value_gradient = tape.allocate(
                "attention_value_gradient", 256 * 8, "Q16.48", "test"
            )
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            workspace, d_al_replicas = allocate_attention_workspace(tape)
            tape.validate()

            builder = BrainfuckBuilder(streaming=True)
            try:
                builder.move_to(position.start)
                builder.emit(",")
                for region in (
                    output_gradient,
                    query,
                    keys,
                    values,
                    attention_weights,
                    key_gradient,
                    value_gradient,
                ):
                    emit_read(builder, region.start, region.length)
                operations = TrainingBackwardOperations(builder, tape)
                query_gradient_words = words(query_gradient.start, 32)
                key_gradient_words = words(key_gradient.start, 256)
                value_gradient_words = words(value_gradient.start, 256)
                operations.attention_backward(
                    position.start,
                    words(output_gradient.start, 32),
                    words(query.start, 32),
                    words(keys.start, 256),
                    words(values.start, 256),
                    words(attention_weights.start, 32),
                    query_gradient_words,
                    key_gradient_words,
                    value_gradient_words,
                    workspace,
                    d_al_replicas,
                )
                emit_words(
                    builder,
                    [
                        *query_gradient_words,
                        *key_gradient_words,
                        *value_gradient_words,
                    ],
                )
                builder.write(program)
            finally:
                builder.close()

            payload = bytes([position_value]) + b"".join(
                struct.pack("<q", value)
                for value in (
                    *output_gradient_values,
                    *query_values,
                    *key_values,
                    *value_values,
                    *attention_weight_values,
                    *initial_key_gradient,
                    *initial_value_gradient,
                )
            )

            expected_query_gradient = [0] * 32
            expected_key_gradient = initial_key_gradient.copy()
            expected_value_gradient = initial_value_gradient.copy()
            for head in range(4):
                head_start = head * 8
                d_aw = [0] * 8
                for element in range(8):
                    model_index = head_start + element
                    for source_index in range(position_value + 1):
                        cache_index = source_index * 32 + model_index
                        d_aw[source_index] = signed64(
                            d_aw[source_index]
                            + fp_mul(
                                output_gradient_values[model_index],
                                value_values[cache_index],
                            )
                        )
                        expected_value_gradient[cache_index] = signed64(
                            expected_value_gradient[cache_index]
                            + fp_mul(
                                attention_weight_values[
                                    head * 8 + source_index
                                ],
                                output_gradient_values[model_index],
                            )
                        )
                dot = 0
                for source_index in range(position_value + 1):
                    dot = signed64(
                        dot
                        + fp_mul(
                            d_aw[source_index],
                            attention_weight_values[
                                head * 8 + source_index
                            ],
                        )
                    )
                d_al = [0] * 8
                for source_index in range(position_value + 1):
                    d_al[source_index] = fp_mul(
                        attention_weight_values[head * 8 + source_index],
                        signed64(d_aw[source_index] - dot),
                    )
                for source_index in range(position_value + 1):
                    for element in range(8):
                        model_index = head_start + element
                        cache_index = source_index * 32 + model_index
                        expected_query_gradient[model_index] = signed64(
                            expected_query_gradient[model_index]
                            + fp_mul(
                                fp_mul(
                                    d_al[source_index],
                                    key_values[cache_index],
                                ),
                                scale,
                            )
                        )
                        expected_key_gradient[cache_index] = signed64(
                            expected_key_gradient[cache_index]
                            + fp_mul(
                                fp_mul(
                                    d_al[source_index],
                                    query_values[model_index],
                                ),
                                scale,
                            )
                        )

            expected = b"".join(
                struct.pack("<q", value)
                for value in (
                    *expected_query_gradient,
                    *expected_key_gradient,
                    *expected_value_gradient,
                )
            )
            actual = run_program(program, payload)
            actual_values = [
                value[0] for value in struct.iter_unpack("<q", actual)
            ]
            expected_values = [
                value[0] for value in struct.iter_unpack("<q", expected)
            ]
            mismatches = [
                (index, left, right)
                for index, (left, right) in enumerate(
                    zip(actual_values, expected_values, strict=True)
                )
                if left != right
            ]
            if mismatches:
                print(f"ATTENTION_MISMATCHES first={mismatches[:24]}")
            self.assertEqual(actual_values, expected_values)

    def test_wide_linear_input_and_weight_gradients(self) -> None:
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
        output_gradient_values = [3 * FP_ONE // 4, -FP_ONE // 2]
        initial_input_gradient = [17, -23, 31]
        initial_weight_gradient = [5, -7, 11, -13, 17, -19]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "wide-backward.bf"
            tape = TapeAllocator()
            source = tape.allocate("source", nin * 8, "Q16.48", "test")
            weights = tape.allocate(
                "weights", nout * nin * 8, "Q16.48", "test"
            )
            output_gradient = tape.allocate(
                "output_gradient", nout * 8, "Q16.48", "test"
            )
            input_gradient = tape.allocate(
                "input_gradient", nin * 8, "Q16.48", "test"
            )
            weight_gradient = tape.allocate(
                "weight_gradient", nout * nin * 8, "Q16.48", "test"
            )
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            workspace = allocate_workspace(tape, nin, nout)
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                for region in (
                    source,
                    weights,
                    output_gradient,
                    input_gradient,
                    weight_gradient,
                ):
                    emit_read(builder, region.start, region.length)
                operations = TrainingBackwardOperations(builder, tape)
                input_gradient_words = words(input_gradient.start, nin)
                weight_gradient_words = words(
                    weight_gradient.start, nout * nin
                )
                operations.wide_linear_backward_input(
                    words(weights.start, nout * nin),
                    words(output_gradient.start, nout),
                    nout,
                    nin,
                    input_gradient_words,
                    workspace,
                )
                operations.wide_linear_backward_weights(
                    words(source.start, nin),
                    words(output_gradient.start, nout),
                    nout,
                    nin,
                    weight_gradient_words,
                    workspace,
                )
                emit_words(
                    builder,
                    [*input_gradient_words, *weight_gradient_words],
                )
                builder.write(program)
            finally:
                builder.close()

            payload_values = (
                *source_values,
                *weight_values,
                *output_gradient_values,
                *initial_input_gradient,
                *initial_weight_gradient,
            )
            payload = b"".join(
                struct.pack("<q", value) for value in payload_values
            )
            expected_input_gradient = []
            for column in range(nin):
                total = initial_input_gradient[column]
                for row in range(nout):
                    total = signed64(
                        total
                        + fp_mul(
                            output_gradient_values[row],
                            weight_values[row * nin + column],
                        )
                    )
                expected_input_gradient.append(total)
            expected_weight_gradient = []
            for row in range(nout):
                for column in range(nin):
                    index = row * nin + column
                    expected_weight_gradient.append(
                        signed64(
                            initial_weight_gradient[index]
                            + fp_mul(
                                output_gradient_values[row],
                                source_values[column],
                            )
                        )
                    )
            expected = b"".join(
                struct.pack("<q", value)
                for value in (
                    *expected_input_gradient,
                    *expected_weight_gradient,
                )
            )
            actual = run_program(program, payload)
            self.assertEqual(
                [value[0] for value in struct.iter_unpack("<q", actual)],
                [value[0] for value in struct.iter_unpack("<q", expected)],
            )

    def test_rmsnorm_backward_accumulates_into_input_gradient(self) -> None:
        source_values = [
            signed64((index - 15) * (FP_ONE // 64))
            for index in range(32)
        ]
        scale_value = 3 * FP_ONE // 2
        mean_epsilon_value = 5 * FP_ONE // 4
        output_gradient_values = [
            signed64((index - 16) * (FP_ONE // 32)) for index in range(32)
        ]
        initial_input_gradient = [index - 9 for index in range(32)]
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "rms-backward.bf"
            tape = TapeAllocator()
            source = tape.allocate("source", 32 * 8, "Q16.48", "test")
            scale = tape.allocate("scale", 8, "Q16.48", "test")
            mean_epsilon = tape.allocate(
                "mean_epsilon", 8, "Q16.48", "test"
            )
            output_gradient = tape.allocate(
                "output_gradient", 32 * 8, "Q16.48", "test"
            )
            input_gradient = tape.allocate(
                "input_gradient", 32 * 8, "Q16.48", "test"
            )
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            lane_length = 32 * 8 + 8
            lane_count = 256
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
                for region in (
                    source,
                    scale,
                    mean_epsilon,
                    output_gradient,
                    input_gradient,
                ):
                    emit_read(builder, region.start, region.length)
                operations = TrainingBackwardOperations(builder, tape)
                input_gradient_words = words(input_gradient.start, 32)
                operations.rmsnorm_backward(
                    words(source.start, 32),
                    words(scale.start, 1)[0],
                    words(mean_epsilon.start, 1)[0],
                    words(output_gradient.start, 32),
                    input_gradient_words,
                    controls,
                    lanes,
                    lane_length,
                    lane_count,
                )
                emit_words(builder, input_gradient_words)
                builder.write(program)
            finally:
                builder.close()

            dot = 0
            for gradient, source_value in zip(
                output_gradient_values,
                source_values,
                strict=True,
            ):
                dot = signed64(dot + fp_mul(gradient, source_value))
            inverse_nms = signed64(
                (FP_ONE << 48)
                // fp_mul(32 * FP_ONE, mean_epsilon_value)
            )
            payload = b"".join(
                struct.pack("<q", value)
                for value in (
                    *source_values,
                    scale_value,
                    mean_epsilon_value,
                    *output_gradient_values,
                    *initial_input_gradient,
                )
            )
            expected = b"".join(
                struct.pack(
                    "<q",
                    signed64(
                        initial
                        + signed64(
                            fp_mul(scale_value, gradient)
                            - fp_mul(
                                inverse_nms,
                                fp_mul(source_value, dot),
                            )
                        )
                    ),
                )
                for initial, gradient, source_value in zip(
                    initial_input_gradient,
                    output_gradient_values,
                    source_values,
                    strict=True,
                )
            )
            self.assertEqual(run_program(program, payload), expected)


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
