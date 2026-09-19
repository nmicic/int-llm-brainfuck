#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate the Phase 2 first complete Brainfuck Adam-update gate."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

from bfgen import BrainfuckBuilder
from bfops import Word
from gen_train_backward import (
    TrainingBackwardLayout,
    emit_whole_sequence_backward,
    gradient_words,
    training_backward_layout,
)
from gen_train_forward import (
    BLOCK_SIZE,
    emit_whole_sequence_forward,
    parameter_words,
    region_words,
)
from layout import Region
from train_backward import FP_ONE
from train_forward import TrainingForwardOperations
from train_update import (
    ADAM_SERIAL_BYTES,
    AdamSerialWorkspace,
    AdamWorkspace,
    TrainingUpdateOperations,
)
from trainops import PARAMETER_COUNT, PARAMETER_TENSORS


# The complete element macro peaks at 339 strided scratch lanes.  One guard
# lane and 1,024-word blocks keep the complete optimizer below the fixed BF8
# tape ceiling while avoiding 112 copies of the same generated block body.
ADAM_BLOCK_WORDS = 1_024
ADAM_LANES = 340


@dataclass(frozen=True)
class TrainingUpdateLayout:
    """Complete first-step state and bounded Adam runtime workspace."""

    backward: TrainingBackwardLayout
    moments: Region
    velocities: Region
    constants: dict[str, Region]
    adam: AdamWorkspace
    serial: AdamSerialWorkspace


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_update_layout(
    adam_block_words: int = ADAM_BLOCK_WORDS,
    adam_lanes: int = ADAM_LANES,
) -> TrainingUpdateLayout:
    if not 1 <= adam_block_words <= ADAM_BLOCK_WORDS:
        raise ValueError("Adam block size must be in 1..1024")
    if adam_lanes < ADAM_LANES:
        raise ValueError("Adam workspace has fewer than 340 guarded lanes")
    backward = training_backward_layout()
    tape = backward.forward.tape
    moments = tape.allocate(
        "adam_moments",
        PARAMETER_COUNT * 8,
        f"{PARAMETER_COUNT} wide-Q16.48 first moments",
        "optimizer",
        alignment=8,
    )
    velocities = tape.allocate(
        "adam_velocities",
        PARAMETER_COUNT * 8,
        f"{PARAMETER_COUNT} wide-Q16.48 second moments",
        "optimizer",
        alignment=8,
    )
    constant_names = (
        "learning_rate",
        "beta1",
        "beta2",
        "one_minus_beta1",
        "one_minus_beta2",
        "epsilon",
        "beta1_power",
        "beta2_power",
        "beta1_power_next",
        "beta2_power_next",
        "beta1_complement",
        "beta2_complement",
        "inverse_beta1_complement",
        "inverse_beta2_complement",
        "clip",
        "negative_clip",
        "schedule_step",
        "scheduled_learning_rate",
    )
    constants = {
        name: tape.allocate(
            f"adam_{name}", 8, "Q16.48", "optimizer step", alignment=8
        )
        for name in constant_names
    }
    lane_length = adam_block_words * 8 + 8
    controls = tape.allocate(
        "adam_block_controls",
        lane_length,
        "traveling word markers",
        "optimizer block",
        alignment=8,
    )
    scratch = tape.allocate(
        "adam_block_scratch",
        adam_lanes * lane_length,
        f"{adam_lanes} overlapping traveling byte lanes",
        "optimizer block",
        alignment=8,
    )
    adam = AdamWorkspace(
        controls,
        scratch,
        adam_block_words,
        adam_lanes,
    )
    row_copy = tape.by_name("row_copy_controls")
    serial = AdamSerialWorkspace(
        Region(
            "adam_serial_lifetime_view",
            row_copy.start,
            ADAM_SERIAL_BYTES,
            "fixed Q16.48 staging and u16 controls",
            "optimizer after backward storage is dead; zeroed before forward reuse",
        )
    )
    serial.validate()
    if serial.region.end > row_copy.end:
        raise AssertionError("serial Adam view exceeds dead row-copy storage")
    tape.validate()
    return TrainingUpdateLayout(
        backward,
        moments,
        velocities,
        constants,
        adam,
        serial,
    )


def tensor_words(region: Region) -> dict[str, list[Word]]:
    all_words = region_words(region)
    result: dict[str, list[Word]] = {}
    offset = 0
    for name, count in PARAMETER_TENSORS:
        result[name] = all_words[offset : offset + count]
        offset += count
    if offset != PARAMETER_COUNT:
        raise AssertionError("optimizer tensor table differs")
    return result


def emit_adam_initial_state(
    builder: BrainfuckBuilder,
    layout: TrainingUpdateLayout,
) -> None:
    """Initialize persistent optimizer constants and beta powers once."""
    base = layout.backward.forward
    update = TrainingUpdateOperations(builder, base.tape)
    values = {
        name: region_words(region)[0]
        for name, region in layout.constants.items()
    }
    one = region_words(layout.backward.constant_one)[0]

    update.ops.set_word(one, FP_ONE)
    learning_rate_raw = FP_ONE // 100
    beta1_raw = FP_ONE * 9 // 10
    beta2_raw = FP_ONE * 95 // 100
    update.ops.set_word(values["learning_rate"], learning_rate_raw)
    update.ops.set_word(values["beta1"], beta1_raw)
    update.ops.set_word(values["beta2"], beta2_raw)
    update.ops.set_word(values["epsilon"], FP_ONE // 100_000_000)
    update.ops.set_word(values["beta1_power"], FP_ONE)
    update.ops.set_word(values["beta2_power"], FP_ONE)
    update.ops.set_word(values["clip"], FP_ONE)
    update.ops.set_word(values["negative_clip"], -FP_ONE)
    update.ops.clear_word(values["schedule_step"])


def emit_adam_update_step(
    builder: BrainfuckBuilder,
    layout: TrainingUpdateLayout,
    schedule_step: Word | None = None,
    runtime_pi: Word | None = None,
) -> None:
    """Advance persistent beta powers and update every parameter once."""
    base = layout.backward.forward
    update = TrainingUpdateOperations(builder, base.tape)
    parameters = parameter_words(base)
    gradients = gradient_words(layout.backward)
    moments = tensor_words(layout.moments)
    velocities = tensor_words(layout.velocities)
    values = {
        name: region_words(region)[0]
        for name, region in layout.constants.items()
    }
    one = region_words(layout.backward.constant_one)[0]
    if schedule_step is None:
        schedule_step = values["schedule_step"]
    if len(schedule_step) != 8:
        raise ValueError("Adam schedule step must be a u64 word")
    if runtime_pi is not None and len(runtime_pi) != 8:
        raise ValueError("Adam runtime pi must be a 64-bit word")

    update.ops.fp_mul(
        values["beta1_power"],
        values["beta1"],
        values["beta1_power_next"],
    )
    update.ops.fp_mul(
        values["beta2_power"],
        values["beta2"],
        values["beta2_power_next"],
    )
    update.ops.copy_word(
        values["beta1_power_next"], values["beta1_power"]
    )
    update.ops.copy_word(
        values["beta2_power_next"], values["beta2_power"]
    )
    update.ops.word_sub(
        one,
        values["beta1_power"],
        values["beta1_complement"],
    )
    update.ops.word_sub(
        one,
        values["beta2_power"],
        values["beta2_complement"],
    )
    update.ops.fp_div(
        one,
        values["beta1_complement"],
        values["inverse_beta1_complement"],
    )
    update.ops.fp_div(
        one,
        values["beta2_complement"],
        values["inverse_beta2_complement"],
    )

    update.cosine_learning_rate(
        schedule_step,
        values["learning_rate"],
        values["scheduled_learning_rate"],
        runtime_pi=runtime_pi,
    )

    for tensor_index, (tensor_name, count) in enumerate(PARAMETER_TENSORS):
        update.ops.word_sub(
            one,
            values["beta1"],
            values["one_minus_beta1"],
        )
        update.ops.word_sub(
            one,
            values["beta2"],
            values["one_minus_beta2"],
        )
        update.adam_update_tensor_serial(
            parameters[tensor_name],
            gradients[tensor_name],
            moments[tensor_name],
            velocities[tensor_name],
            values["scheduled_learning_rate"],
            values["beta1"],
            values["beta2"],
            values["one_minus_beta1"],
            values["one_minus_beta2"],
            values["epsilon"],
            values["inverse_beta1_complement"],
            values["inverse_beta2_complement"],
            values["clip"],
            values["negative_clip"],
            layout.serial,
            clear_workspace_after=(
                tensor_index + 1 == len(PARAMETER_TENSORS)
            ),
        )


def emit_first_adam_update(
    builder: BrainfuckBuilder,
    layout: TrainingUpdateLayout,
) -> None:
    """Initialize Adam and execute the exact first update diagnostic."""
    emit_adam_initial_state(builder, layout)
    emit_adam_update_step(builder, layout)


def generate(
    output: Path,
    map_path: Path | None,
    expected_positions: int = 7,
) -> tuple[int, str]:
    if not 1 <= expected_positions <= BLOCK_SIZE:
        raise ValueError("expected update positions must be in 1..8")
    layout = training_update_layout()
    base = layout.backward.forward
    builder = BrainfuckBuilder(direct_output=output)
    try:
        for region in (base.parameters, base.sequence_length, base.tokens):
            for cell in range(region.start, region.end):
                builder.move_to(cell)
                builder.emit(",")
        operations = TrainingForwardOperations(builder, base.tape)
        operations.ops.byte_equal_constant(
            base.sequence_length.start,
            expected_positions,
            base.valid.start,
        )
        operations.ops.is_zero(base.valid.start, base.invalid.start)

        def emit_valid(program: BrainfuckBuilder) -> None:
            emit_whole_sequence_forward(program, base)
            emit_whole_sequence_backward(program, layout.backward)
            emit_first_adam_update(program, layout)
            program.print_constant(b"BFAD", base.output_byte.start)
            for region in (
                base.loss,
                layout.constants["beta1_power"],
                layout.constants["beta2_power"],
                layout.constants["scheduled_learning_rate"],
                base.parameters,
                layout.backward.gradients,
                layout.moments,
                layout.velocities,
            ):
                for cell in range(region.start, region.end):
                    program.move_to(cell)
                    program.emit(".")
            program.move_to(base.valid.start)

        builder.if_nonzero_once(base.valid.start, emit_valid)

        def emit_invalid(program: BrainfuckBuilder) -> None:
            program.print_constant(b"UPDATE_ERROR\n", base.output_byte.start)

        builder.if_nonzero_once(base.invalid.start, emit_invalid)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(
            base.tape.render_map("Phase 2 first-Adam-update tape map"),
            encoding="utf-8",
        )
    return output.stat().st_size, sha256(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--positions", type=int, default=7)
    arguments = parser.parse_args()
    size, digest = generate(
        arguments.output,
        arguments.map,
        arguments.positions,
    )
    print(f"generated={arguments.output} bytes={size}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
