#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Small exact Brainfuck gates for the Phase 2 Adam element update."""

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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from bfgen import BrainfuckBuilder  # noqa: E402
from gen_train_update import (  # noqa: E402
    ADAM_BLOCK_WORDS,
    ADAM_LANES,
    training_update_layout,
)
from layout import TAPE_CELLS, TapeAllocator  # noqa: E402
from train_update import (  # noqa: E402
    ADAM_SERIAL_BYTES,
    AdamSerialWorkspace,
    AdamWorkspace,
    TrainingUpdateOperations,
)
from tools import train_snapshot  # noqa: E402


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


def fp_div(numerator: int, denominator: int) -> int:
    if denominator == 0:
        return 0
    magnitude = (abs(numerator) << 48) // abs(denominator)
    if (numerator < 0) != (denominator < 0):
        magnitude = -magnitude
    return signed64(magnitude)


def fp_sqrt_fast(value: int) -> int:
    if value <= 0:
        return 0
    root = 1 << ((value.bit_length() + 1) // 2)
    for _ in range(5):
        following = (root + value // root) >> 1
        if following >= root:
            break
        root = following
    return signed64(root << 24)


def words(start: int, count: int) -> list[list[int]]:
    return [
        list(range(start + 8 * index, start + 8 * (index + 1)))
        for index in range(count)
    ]


def snapshot_values(path: Path) -> dict[int, list[int]]:
    """Read every canonical BFS2 array in tensor-major order."""
    source = path.read_bytes()
    offset = train_snapshot.HEADER.size
    arrays = {kind: [] for kind in train_snapshot.ARRAY_KINDS}
    for tensor_index, (_, expected_count) in enumerate(
        train_snapshot.TENSORS
    ):
        for expected_kind in train_snapshot.ARRAY_KINDS:
            actual_tensor, actual_kind, count = (
                train_snapshot.ARRAY_HEADER.unpack_from(source, offset)
            )
            offset += train_snapshot.ARRAY_HEADER.size
            if (actual_tensor, actual_kind, count) != (
                tensor_index,
                expected_kind,
                expected_count,
            ):
                raise ValueError("snapshot array order differs")
            size = count * 8
            arrays[expected_kind].extend(
                value[0]
                for value in struct.iter_unpack(
                    "<q", source[offset : offset + size]
                )
            )
            offset += size
    if offset != len(source):
        raise ValueError("snapshot has trailing bytes")
    return arrays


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
        f"UPDATE_OP_CASE program_bytes={program.stat().st_size} "
        f"{completed.stderr.decode('ascii').strip()}"
    )
    return completed.stdout


def adam_expected(
    parameter: int,
    gradient: int,
    moment: int,
    velocity: int,
    constants: dict[str, int],
) -> tuple[int, int, int, int]:
    clipped = min(FP_ONE, max(-FP_ONE, gradient))
    moment = signed64(
        fp_mul(constants["beta1"], moment)
        + fp_mul(constants["one_minus_beta1"], clipped)
    )
    velocity = signed64(
        fp_mul(constants["beta2"], velocity)
        + fp_mul(
            constants["one_minus_beta2"],
            fp_mul(clipped, clipped),
        )
    )
    corrected_moment = fp_mul(
        moment, constants["inverse_beta1_correction"]
    )
    corrected_velocity = fp_mul(
        velocity, constants["inverse_beta2_correction"]
    )
    denominator = signed64(
        fp_sqrt_fast(corrected_velocity) + constants["epsilon"]
    )
    numerator = fp_mul(constants["learning_rate"], corrected_moment)
    parameter = signed64(parameter - fp_div(numerator, denominator))
    return parameter, 0, moment, velocity


class TrainingUpdateOperationTests(unittest.TestCase):
    def test_pinned_complete_first_update_matches_operation_order(self) -> None:
        before_path = ROOT / "reference/training/first-gradients.bfs"
        after_path = ROOT / "reference/training/post-step-0001.bfs"
        before_snapshot = train_snapshot.parse(before_path)
        after_snapshot = train_snapshot.parse(after_path)
        self.assertEqual(before_snapshot.loss, after_snapshot.loss)

        beta1 = FP_ONE * 9 // 10
        beta2 = FP_ONE * 95 // 100
        constants = {
            "learning_rate": FP_ONE // 100,
            "beta1": beta1,
            "beta2": beta2,
            "one_minus_beta1": FP_ONE - beta1,
            "one_minus_beta2": FP_ONE - beta2,
            "epsilon": FP_ONE // 100_000_000,
            "inverse_beta1_correction": fp_div(
                FP_ONE, FP_ONE - beta1
            ),
            "inverse_beta2_correction": fp_div(
                FP_ONE, FP_ONE - beta2
            ),
            "clip": FP_ONE,
            "negative_clip": -FP_ONE,
        }
        before = snapshot_values(before_path)
        after = snapshot_values(after_path)
        for index, state in enumerate(
            zip(
                before[1],
                before[2],
                before[3],
                before[4],
                strict=True,
            )
        ):
            self.assertEqual(
                adam_expected(*state, constants),
                (
                    after[1][index],
                    after[2][index],
                    after[3][index],
                    after[4][index],
                ),
                f"Adam state differs at canonical parameter {index}",
            )
        self.assertEqual(len(before[1]), train_snapshot.PARAMETER_COUNT)

    def test_cosine_schedule_matches_pinned_steps_zero_and_nineteen(self) -> None:
        first = train_snapshot.parse(
            ROOT / "reference/training/post-step-0001.bfs"
        )
        twentieth = train_snapshot.parse(
            ROOT / "reference/training/post-step-0020.bfs"
        )
        cases = (
            (0, first.learning_rate),
            (19, twentieth.learning_rate),
        )
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "cosine-schedule.bf"
            tape = TapeAllocator()
            step = tape.allocate("step", 8, "u64", "test")
            base_rate = tape.allocate("base_rate", 8, "Q16.48", "test")
            scheduled = tape.allocate("scheduled", 8, "Q16.48", "test")
            runtime_pi = tape.allocate("runtime_pi", 8, "Q16.48", "test")
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                operations = TrainingUpdateOperations(builder, tape)
                operations.ops.set_word(
                    words(base_rate.start, 1)[0], FP_ONE // 100
                )
                operations.ops.fp_compute_pi(words(runtime_pi.start, 1)[0])
                for cell in range(runtime_pi.start, runtime_pi.end):
                    builder.move_to(cell)
                    builder.emit(".")
                for _ in cases:
                    for cell in range(step.start, step.start + 2):
                        builder.move_to(cell)
                        builder.emit(",")
                    operations.cosine_learning_rate(
                        words(step.start, 1)[0],
                        words(base_rate.start, 1)[0],
                        words(scheduled.start, 1)[0],
                        runtime_pi=words(runtime_pi.start, 1)[0],
                    )
                    for cell in range(scheduled.start, scheduled.end):
                        builder.move_to(cell)
                        builder.emit(".")
                builder.write(program)
            finally:
                builder.close()
            payload = b"".join(struct.pack("<H", step) for step, _ in cases)
            expected = struct.pack("<q", 884_279_719_003_552) + b"".join(
                struct.pack("<q", rate) for _, rate in cases
            )
            self.assertEqual(run_program(program, payload), expected)

    def test_full_update_workspace_fits_machine_profile(self) -> None:
        layout = training_update_layout()
        high_water = max(
            region.end for region in layout.backward.forward.tape.regions
        )
        self.assertEqual(ADAM_BLOCK_WORDS, 1_024)
        self.assertEqual(ADAM_LANES, 340)
        self.assertEqual(layout.adam.lane_length, 8_200)
        self.assertEqual(high_water, 4_148_088)
        self.assertLess(high_water, TAPE_CELLS)

    def test_compact_trainer_update_workspace_leaves_preprocess_room(self) -> None:
        layout = training_update_layout(adam_block_words=512)
        high_water = max(
            region.end for region in layout.backward.forward.tape.regions
        )
        self.assertEqual(layout.adam.max_count, 512)
        self.assertEqual(layout.adam.lane_length, 4_104)
        self.assertEqual(high_water, 2_751_352)
        self.assertGreaterEqual(TAPE_CELLS - high_water, 1_442_952)

    def test_adam_block_matches_clipping_bias_and_clearing(self) -> None:
        parameters = [
            FP_ONE // 3,
            -(FP_ONE // 5),
            FP_ONE // 11,
            -(FP_ONE // 7),
            FP_ONE // 13,
            -(FP_ONE // 17),
        ]
        gradients = [
            2 * FP_ONE,
            -2 * FP_ONE,
            FP_ONE // 3,
            0,
            FP_ONE + 1,
            -FP_ONE - 1,
        ]
        moments = [
            FP_ONE // 64,
            -(FP_ONE // 96),
            FP_ONE // 128,
            0,
            -(FP_ONE // 160),
            FP_ONE // 192,
        ]
        velocities = [
            FP_ONE // 32,
            FP_ONE // 48,
            FP_ONE // 80,
            0,
            FP_ONE // 112,
            FP_ONE // 144,
        ]
        beta1 = FP_ONE * 9 // 10
        beta2 = FP_ONE * 95 // 100
        constants = {
            "learning_rate": FP_ONE // 100,
            "beta1": beta1,
            "beta2": beta2,
            "one_minus_beta1": FP_ONE - beta1,
            "one_minus_beta2": FP_ONE - beta2,
            "epsilon": FP_ONE // 100_000_000,
            "inverse_beta1_correction": fp_div(FP_ONE, FP_ONE - beta1),
            "inverse_beta2_correction": fp_div(FP_ONE, FP_ONE - beta2),
            "clip": FP_ONE,
            "negative_clip": -FP_ONE,
        }
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "adam-elements.bf"
            tape = TapeAllocator()
            parameter_region = tape.allocate(
                "parameters", len(parameters) * 8, "Q16.48", "test"
            )
            gradient_region = tape.allocate(
                "gradients", len(gradients) * 8, "Q16.48", "test"
            )
            moment_region = tape.allocate(
                "moments", len(moments) * 8, "Q16.48", "test"
            )
            velocity_region = tape.allocate(
                "velocities", len(velocities) * 8, "Q16.48", "test"
            )
            constant_regions = {
                name: tape.allocate(name, 8, "Q16.48", "test")
                for name in constants
            }
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            max_count = 3
            controls = tape.allocate(
                "adam_controls", max_count * 8 + 8, "markers", "test"
            )
            # Match the complete generator's guarded peak lane count.
            lane_count = ADAM_LANES
            lane_length = max_count * 8 + 8
            scratch = tape.allocate(
                "adam_traveling_scratch",
                lane_count * lane_length,
                "strided scratch",
                "test",
            )
            workspace = AdamWorkspace(
                controls,
                scratch,
                max_count,
                lane_count,
            )
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                for region in (
                    parameter_region,
                    gradient_region,
                    moment_region,
                    velocity_region,
                ):
                    for cell in range(region.start, region.end):
                        builder.move_to(cell)
                        builder.emit(",")
                operations = TrainingUpdateOperations(builder, tape)
                for name, value in constants.items():
                    operations.ops.set_word(
                        words(constant_regions[name].start, 1)[0], value
                    )
                parameter_words = words(parameter_region.start, len(parameters))
                gradient_words = words(gradient_region.start, len(gradients))
                moment_words = words(moment_region.start, len(moments))
                velocity_words = words(velocity_region.start, len(velocities))
                constant_words = {
                    name: words(region.start, 1)[0]
                    for name, region in constant_regions.items()
                }
                for offset in range(0, len(parameters), max_count):
                    following = offset + max_count
                    operations.adam_update_block(
                        parameter_words[offset:following],
                        gradient_words[offset:following],
                        moment_words[offset:following],
                        velocity_words[offset:following],
                        constant_words["learning_rate"],
                        constant_words["beta1"],
                        constant_words["beta2"],
                        constant_words["one_minus_beta1"],
                        constant_words["one_minus_beta2"],
                        constant_words["epsilon"],
                        constant_words["inverse_beta1_correction"],
                        constant_words["inverse_beta2_correction"],
                        constant_words["clip"],
                        constant_words["negative_clip"],
                        workspace,
                    )
                for vector in (
                    parameter_words,
                    gradient_words,
                    moment_words,
                    velocity_words,
                ):
                    for word in vector:
                        for cell in word:
                            builder.move_to(cell)
                            builder.emit(".")
                builder.write(program)
            finally:
                builder.close()

            payload = b"".join(
                struct.pack("<q", value)
                for value in (*parameters, *gradients, *moments, *velocities)
            )
            updated = [
                adam_expected(parameter, gradient, moment, velocity, constants)
                for parameter, gradient, moment, velocity in zip(
                    parameters,
                    gradients,
                    moments,
                    velocities,
                    strict=True,
                )
            ]
            expected_values = [
                *(item[0] for item in updated),
                *(item[1] for item in updated),
                *(item[2] for item in updated),
                *(item[3] for item in updated),
            ]
            expected = b"".join(
                struct.pack("<q", value) for value in expected_values
            )
            self.assertEqual(run_program(program, payload), expected)

    def test_serial_tensor_rotation_matches_and_clears_forward_overlay(self) -> None:
        parameters = [FP_ONE // 3, -(FP_ONE // 5), FP_ONE // 11]
        gradients = [2 * FP_ONE, -2 * FP_ONE, FP_ONE // 3]
        moments = [FP_ONE // 64, -(FP_ONE // 96), FP_ONE // 128]
        velocities = [FP_ONE // 32, FP_ONE // 48, FP_ONE // 80]
        beta1 = FP_ONE * 9 // 10
        beta2 = FP_ONE * 95 // 100
        constants = {
            "learning_rate": FP_ONE // 100,
            "beta1": beta1,
            "beta2": beta2,
            "one_minus_beta1": FP_ONE - beta1,
            "one_minus_beta2": FP_ONE - beta2,
            "epsilon": FP_ONE // 100_000_000,
            "inverse_beta1_correction": fp_div(FP_ONE, FP_ONE - beta1),
            "inverse_beta2_correction": fp_div(FP_ONE, FP_ONE - beta2),
            "clip": FP_ONE,
            "negative_clip": -FP_ONE,
        }
        # This byte occupies row_copy_controls[81] in the lifetime overlay.
        # Without the post-Adam reset, the next pass's `+` wraps it to zero
        # and terminates a 256-byte traveling row copy 175 cells too early.
        self.assertEqual(
            (constants["inverse_beta1_correction"] >> 8) & 0xFF,
            0xFF,
        )
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "adam-serial.bf"
            tape = TapeAllocator()
            parameter_region = tape.allocate(
                "parameters", len(parameters) * 8, "Q16.48", "test"
            )
            gradient_region = tape.allocate(
                "gradients", len(gradients) * 8, "Q16.48", "test"
            )
            moment_region = tape.allocate(
                "moments", len(moments) * 8, "Q16.48", "test"
            )
            velocity_region = tape.allocate(
                "velocities", len(velocities) * 8, "Q16.48", "test"
            )
            constant_regions = {
                name: tape.allocate(name, 8, "Q16.48", "test")
                for name in constants
            }
            serial_region = tape.allocate(
                "adam_serial",
                ADAM_SERIAL_BYTES,
                "fixed staging and controls",
                "test",
            )
            tape.allocate("arith_scratch", 4_096, "typed scratch", "test")
            tape.validate()
            builder = BrainfuckBuilder(streaming=True)
            try:
                for region in (
                    parameter_region,
                    gradient_region,
                    moment_region,
                    velocity_region,
                ):
                    for cell in range(region.start, region.end):
                        builder.move_to(cell)
                        builder.emit(",")
                operations = TrainingUpdateOperations(builder, tape)
                for name, value in constants.items():
                    operations.ops.set_word(
                        words(constant_regions[name].start, 1)[0], value
                    )
                parameter_words = words(
                    parameter_region.start, len(parameters)
                )
                gradient_words = words(gradient_region.start, len(gradients))
                moment_words = words(moment_region.start, len(moments))
                velocity_words = words(
                    velocity_region.start, len(velocities)
                )
                constant_words = {
                    name: words(region.start, 1)[0]
                    for name, region in constant_regions.items()
                }
                serial_workspace = AdamSerialWorkspace(serial_region)
                operations.adam_update_tensor_serial(
                    parameter_words,
                    gradient_words,
                    moment_words,
                    velocity_words,
                    constant_words["learning_rate"],
                    constant_words["beta1"],
                    constant_words["beta2"],
                    constant_words["one_minus_beta1"],
                    constant_words["one_minus_beta2"],
                    constant_words["epsilon"],
                    constant_words["inverse_beta1_correction"],
                    constant_words["inverse_beta2_correction"],
                    constant_words["clip"],
                    constant_words["negative_clip"],
                    serial_workspace,
                    clear_workspace_after=True,
                )
                for vector in (
                    parameter_words,
                    gradient_words,
                    moment_words,
                    velocity_words,
                ):
                    for word in vector:
                        for cell in word:
                            builder.move_to(cell)
                            builder.emit(".")
                for cell in range(serial_region.start, serial_region.end):
                    builder.move_to(cell)
                    builder.emit(".")
                builder.write(program)
            finally:
                builder.close()

            payload = b"".join(
                struct.pack("<q", value)
                for value in (*parameters, *gradients, *moments, *velocities)
            )
            updated = [
                adam_expected(parameter, gradient, moment, velocity, constants)
                for parameter, gradient, moment, velocity in zip(
                    parameters,
                    gradients,
                    moments,
                    velocities,
                    strict=True,
                )
            ]
            expected_values = [
                *(item[0] for item in updated),
                *(item[1] for item in updated),
                *(item[2] for item in updated),
                *(item[3] for item in updated),
            ]
            expected = b"".join(
                struct.pack("<q", value) for value in expected_values
            ) + bytes(ADAM_SERIAL_BYTES)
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
