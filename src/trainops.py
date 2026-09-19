#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Reusable Brainfuck operations and layout for Phase 2 training."""

from __future__ import annotations

from dataclasses import dataclass

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool, StridedScratchPool
from layout import Region, TapeAllocator


FP_ONE_RAW = 1 << 48
STD_02_RAW = FP_ONE_RAW // 50
PARAMETER_TENSORS = (
    ("wte", 864),
    ("wpe", 256),
    ("lm_head", 864),
    ("layers.0.attn_wq", 1_024),
    ("layers.0.attn_wk", 1_024),
    ("layers.0.attn_wv", 1_024),
    ("layers.0.attn_wo", 1_024),
    ("layers.0.mlp_fc1", 4_096),
    ("layers.0.mlp_fc2", 4_096),
)
PARAMETER_COUNT = sum(count for _, count in PARAMETER_TENSORS)
PARAMETER_SEGMENTS = (
    (sum(count for _, count in PARAMETER_TENSORS[:6]), STD_02_RAW),
    (PARAMETER_TENSORS[6][1], 0),
    (PARAMETER_TENSORS[7][1], STD_02_RAW),
    (PARAMETER_TENSORS[8][1], 0),
)
if sum(count for count, _ in PARAMETER_SEGMENTS) != PARAMETER_COUNT:
    raise AssertionError("parameter initialization segments differ")
INDEX_TRAVEL_LANES = 22
INDEX_TRAVEL_SCRATCH_LANE = 18


@dataclass(frozen=True)
class ParameterInitLayout:
    tape: TapeAllocator
    output_byte: Region
    rng_state: Region
    mean: Region
    deviation: Region
    gaussian: Region
    index: Region
    total_remaining: Region
    segment_remaining: Region
    one: Region
    phase: Region
    run: Region
    segment_active: Region
    segment_done: Region
    transition_match: Region
    transition_active: Region
    forward_digits: Region
    backward_digits: Region
    fixed_scratch: Region
    parameters: Region
    traveling: Region
    lane_length: int

    def lane(self, index: int, offset: int = 0) -> int:
        return self.traveling.start + index * self.lane_length + offset


def parameter_init_layout(parameter_count: int) -> ParameterInitLayout:
    if not 1 <= parameter_count <= 65_535:
        raise ValueError("parameter count must fit in u16")
    tape = TapeAllocator()
    output_byte = tape.allocate("output_byte", 1, "byte", "diagnostic output")
    rng_state = tape.allocate("rng_state", 8, "u64", "entire training")
    mean = tape.allocate("gaussian_mean", 8, "Q16.48", "initialization")
    deviation = tape.allocate(
        "gaussian_deviation", 8, "Q16.48", "initialization"
    )
    gaussian = tape.allocate(
        "gaussian_result", 8, "Q16.48", "initialization"
    )
    index = tape.allocate("parameter_index", 2, "u16", "initialization")
    total_remaining = tape.allocate(
        "parameters_remaining", 2, "u16", "initialization"
    )
    segment_remaining = tape.allocate(
        "segment_remaining", 2, "u16", "initialization"
    )
    one = tape.allocate("one_u16", 2, "u16", "initialization")
    phase = tape.allocate("segment_phase", 1, "u8", "initialization")
    run = tape.allocate("initialization_run", 1, "boolean", "initialization")
    segment_active = tape.allocate(
        "segment_active", 1, "boolean", "initialization"
    )
    segment_done = tape.allocate(
        "segment_done", 1, "boolean", "initialization"
    )
    transition_match = tape.allocate(
        "transition_match", 1, "boolean", "initialization"
    )
    transition_active = tape.allocate(
        "transition_active", 1, "boolean", "initialization"
    )
    forward_digits = tape.allocate(
        "index_forward_digits", 4, "four radix-16 digits", "indexed store"
    )
    backward_digits = tape.allocate(
        "index_backward_digits", 4, "four radix-16 digits", "indexed store"
    )
    fixed_scratch = tape.allocate(
        "initialization_fixed_scratch",
        4_096,
        "typed byte scratch",
        "initialization",
    )
    parameters = tape.allocate(
        "parameters",
        parameter_count * 8,
        f"{parameter_count} Q16.48 words in canonical tensor order",
        "entire training",
    )
    lane_length = parameter_count * 8 + 8
    traveling = tape.allocate(
        "indexed_store_traveling_workspace",
        INDEX_TRAVEL_LANES * lane_length,
        f"{INDEX_TRAVEL_LANES} byte lanes of stride {lane_length}",
        "parameter initialization",
    )
    tape.validate()
    return ParameterInitLayout(
        tape,
        output_byte,
        rng_state,
        mean,
        deviation,
        gaussian,
        index,
        total_remaining,
        segment_remaining,
        one,
        phase,
        run,
        segment_active,
        segment_done,
        transition_match,
        transition_active,
        forward_digits,
        backward_digits,
        fixed_scratch,
        parameters,
        traveling,
        lane_length,
    )


def _split_index_nibbles(
    ops: BFOperations,
    index: list[int],
    digits: list[int],
) -> None:
    if len(index) != 2 or len(digits) != 4:
        raise ValueError("u16 nibble split width differs")

    def split_byte(source: int, low: int, high: int) -> None:
        ops.copy_byte(source, high)
        for _ in range(4):
            ops.shift_right_one([high], [high], arithmetic=False)
        with ops.scratch() as shifted_cell:
            shifted = shifted_cell[0]
            ops.copy_byte(high, shifted)
            for _ in range(4):
                ops.shift_left_one([shifted], [shifted])
            ops.byte_difference(source, shifted, low)

    split_byte(index[0], digits[0], digits[1])
    split_byte(index[1], digits[2], digits[3])


def emit_indexed_parameter_store(
    builder: BrainfuckBuilder,
    layout: ParameterInitLayout,
    ops: BFOperations,
) -> None:
    """Store one fixed result at a runtime u16 index and return to anchor."""
    anchor = builder.pointer
    index = [layout.index.start, layout.index.start + 1]
    forward_fixed = list(
        range(layout.forward_digits.start, layout.forward_digits.end)
    )
    backward_fixed = list(
        range(layout.backward_digits.start, layout.backward_digits.end)
    )
    _split_index_nibbles(ops, index, forward_fixed)
    ops.copy_word(forward_fixed, backward_fixed)

    forward = [layout.lane(lane) for lane in range(4)]
    backward = [layout.lane(lane) for lane in range(4, 8)]
    carried = [layout.lane(lane) for lane in range(8, 16)]
    forward_control = layout.lane(16)
    backward_control = layout.lane(17)
    scratch_start = layout.lane(INDEX_TRAVEL_SCRATCH_LANE)
    scratch_lanes = INDEX_TRAVEL_LANES - INDEX_TRAVEL_SCRATCH_LANE
    travel_ops = BFOperations(
        builder,
        StridedScratchPool(
            scratch_start,
            layout.lane_length,
            scratch_lanes,
        ),
    )
    travel_ops.copy_word(forward_fixed, forward)
    travel_ops.copy_word(backward_fixed, backward)
    travel_ops.copy_word(
        list(range(layout.gaussian.start, layout.gaussian.end)),
        carried,
    )
    levels = (
        (forward[0], backward[0], 1),
        (forward[1], backward[1], 16),
        (forward[2], backward[2], 256),
        (forward[3], backward[3], 4_096),
    )
    levels = tuple(
        level
        for level in levels
        if level[2] < layout.parameters.length // 8
    )

    def shifted_ops(offset: int) -> BFOperations:
        return BFOperations(
            builder,
            StridedScratchPool(
                scratch_start + offset,
                layout.lane_length,
                scratch_lanes,
            ),
        )

    offset = 0
    for forward_digit, _, record_stride in reversed(levels):
        cell_stride = 8 * record_stride
        current_ops = shifted_ops(offset)
        current_digit = forward_digit + offset
        current_control = forward_control + offset
        current_ops.nonzero(current_digit, current_control)
        builder.move_to(current_control)
        builder.emit("[")
        builder.clear_here()
        builder.move_to(current_digit)
        builder.emit("-")
        builder.move_to(current_control)
        for values in (forward, backward, carried):
            current_ops.copy_word(
                [cell + offset for cell in values],
                [cell + offset + cell_stride for cell in values],
            )
        current_ops.nonzero(
            current_digit, current_control + cell_stride
        )
        builder.move_to(current_control + cell_stride)
        builder.emit("]")
        offset += cell_stride

    current_ops = shifted_ops(offset)
    current_parameter = [
        layout.parameters.start + offset + byte for byte in range(8)
    ]
    current_ops.copy_word(
        [cell + offset for cell in carried],
        current_parameter,
    )

    for _, backward_digit, record_stride in levels:
        cell_stride = 8 * record_stride
        current_ops = shifted_ops(offset)
        current_digit = backward_digit + offset
        current_control = backward_control + offset
        current_ops.nonzero(current_digit, current_control)
        builder.move_to(current_control)
        builder.emit("[")
        builder.clear_here()
        builder.move_to(current_digit)
        builder.emit("-")
        builder.move_to(current_control)
        current_ops.copy_word(
            [cell + offset for cell in backward],
            [cell + offset - cell_stride for cell in backward],
        )
        current_ops.nonzero(
            current_digit, current_control - cell_stride
        )
        builder.move_to(current_control - cell_stride)
        builder.emit("]")
        offset -= cell_stride

    if offset != 0:
        raise AssertionError("indexed-store traveling offset did not return")
    builder.move_to(anchor)


def emit_parameter_initialization(
    builder: BrainfuckBuilder,
    layout: ParameterInitLayout,
    segments: tuple[tuple[int, int], ...],
) -> None:
    """Initialize all parameters with the exact C Gaussian/RNG order."""
    if not segments or any(count <= 0 for count, _ in segments):
        raise ValueError("parameter segments must be nonempty")
    if sum(count for count, _ in segments) != layout.parameters.length // 8:
        raise ValueError("parameter segments do not cover the layout")
    ops = BFOperations(
        builder,
        LinearScratchPool(
            layout.fixed_scratch.start,
            layout.fixed_scratch.length,
        ),
    )
    rng_state = list(range(layout.rng_state.start, layout.rng_state.end))
    mean = list(range(layout.mean.start, layout.mean.end))
    deviation = list(range(layout.deviation.start, layout.deviation.end))
    gaussian = list(range(layout.gaussian.start, layout.gaussian.end))
    index = list(range(layout.index.start, layout.index.end))
    total_remaining = list(
        range(layout.total_remaining.start, layout.total_remaining.end)
    )
    segment_remaining = list(
        range(layout.segment_remaining.start, layout.segment_remaining.end)
    )
    one = list(range(layout.one.start, layout.one.end))
    ops.clear_word(mean)
    ops.set_word(deviation, segments[0][1])
    ops.clear_word(index)
    ops.set_word(total_remaining, sum(count for count, _ in segments))
    ops.set_word(segment_remaining, segments[0][0])
    ops.set_word(one, 1)
    builder.set_byte(layout.phase.start, 0)
    builder.set_byte(layout.run.start, 1)
    builder.move_to(layout.run.start)
    builder.emit("[")
    builder.clear_here()
    ops.fp_gaussian(rng_state, mean, deviation, gaussian)
    emit_indexed_parameter_store(builder, layout, ops)
    ops.increment_word(index)
    ops.word_sub(total_remaining, one, total_remaining)
    ops.word_sub(segment_remaining, one, segment_remaining)
    ops.word_nonzero(segment_remaining, layout.segment_active.start)
    ops.is_zero(layout.segment_active.start, layout.segment_done.start)

    def advance_segment(program: BrainfuckBuilder) -> None:
        program.move_to(layout.phase.start)
        program.emit("+")
        program.move_to(layout.segment_done.start)
        for next_phase, (count, deviation_raw) in enumerate(
            segments[1:], start=1
        ):
            ops.byte_equal_constant(
                layout.phase.start,
                next_phase,
                layout.transition_match.start,
            )
            ops.nonzero(
                layout.transition_match.start,
                layout.transition_active.start,
            )

            def select_segment(
                inner: BrainfuckBuilder,
                selected_count: int = count,
                selected_deviation: int = deviation_raw,
            ) -> None:
                ops.set_word(segment_remaining, selected_count)
                ops.set_word(deviation, selected_deviation)

            program.if_nonzero_once(
                layout.transition_active.start, select_segment
            )
        program.move_to(layout.segment_done.start)

    builder.if_nonzero_once(layout.segment_done.start, advance_segment)
    ops.word_nonzero(total_remaining, layout.run.start)
    builder.move_to(layout.run.start)
    builder.emit("]")
    builder.move_to(layout.run.start)


def emit_parameter_init_record(
    builder: BrainfuckBuilder,
    layout: ParameterInitLayout,
) -> None:
    """Emit BFPI, final RNG state, then canonical parameter words."""
    builder.print_constant(b"BFPI", layout.output_byte.start)
    for region in (layout.rng_state, layout.parameters):
        for cell in range(region.start, region.end):
            builder.move_to(cell)
            builder.emit(".")
