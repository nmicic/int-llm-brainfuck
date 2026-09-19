#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate incremental Phase 2 Brainfuck training diagnostics."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool, StridedScratchPool
from layout import Region, TapeAllocator


DATASET_BYTES = 228_145
DATASET_DOCUMENTS = 32_033
TRAVELING_STATE_LANES = 3
TRAVELING_CONTROL_LANES = 1
TRAVELING_SCRATCH_LANES = 9
SHUFFLE_LANES = 60
SHUFFLE_SCRATCH_LANE = 25
TOKENIZER_GROUP_SIZE = 9


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class DatasetLayout:
    tape: TapeAllocator
    output_byte: Region
    valid: Region
    invalid: Region
    raw: Region
    traveling: Region
    fixed_scratch: Region
    document_order: Region | None
    tokenizer_seen: Region | None
    tokenizer_config: Region | None
    lane_length: int
    shuffle_lane_length: int | None

    def lane(self, index: int) -> int:
        return self.traveling.start + index * self.lane_length


def dataset_layout(
    input_bytes: int,
    shuffle_documents: int | None = None,
    *,
    tokenizer: bool = False,
) -> DatasetLayout:
    if input_bytes <= 0:
        raise ValueError("dataset diagnostic input must be nonempty")
    if shuffle_documents is not None and not 1 <= shuffle_documents <= 65_535:
        raise ValueError("shuffle document count must fit in u16")
    tape = TapeAllocator()
    output_byte = tape.allocate("output_byte", 1, "byte", "diagnostic output")
    valid = tape.allocate("dataset_valid", 1, "boolean", "dataset gate")
    invalid = tape.allocate("dataset_invalid", 1, "boolean", "dataset gate")
    raw = tape.allocate(
        "dataset_raw",
        input_bytes + 1,
        "input bytes plus EOF-zero cell",
        "entire training",
    )
    lane_length = input_bytes + 2
    lane_count = (
        TRAVELING_STATE_LANES
        + TRAVELING_CONTROL_LANES
        + TRAVELING_SCRATCH_LANES
    )
    dataset_workspace_length = lane_count * lane_length
    shuffle_lane_length = (
        2 * shuffle_documents + 2
        if shuffle_documents is not None
        else None
    )
    shuffle_workspace_length = (
        SHUFFLE_LANES * shuffle_lane_length
        if shuffle_lane_length is not None
        else 0
    )
    traveling = tape.allocate(
        "dataset_traveling_workspace",
        max(dataset_workspace_length, shuffle_workspace_length),
        f"union of {lane_count} dataset lanes and shuffle workspace",
        "dataset decoding and pre-initialization shuffle",
    )
    fixed_scratch = tape.allocate(
        "dataset_fixed_scratch",
        256,
        "typed byte scratch",
        "dataset finalization",
    )
    document_order = (
        tape.allocate(
            "document_order",
            2 * shuffle_documents,
            "u16 document indices",
            "training",
        )
        if shuffle_documents is not None
        else None
    )
    tokenizer_seen = (
        tape.allocate(
            "tokenizer_seen",
            256,
            "one presence byte per possible input byte",
            "entire training",
        )
        if tokenizer
        else None
    )
    tokenizer_config = (
        tape.allocate(
            "tokenizer_config",
            4,
            "u16 num_uchars followed by u16 vocab_size",
            "entire training",
        )
        if tokenizer
        else None
    )
    tape.validate()
    return DatasetLayout(
        tape,
        output_byte,
        valid,
        invalid,
        raw,
        traveling,
        fixed_scratch,
        document_order,
        tokenizer_seen,
        tokenizer_config,
        lane_length,
        shuffle_lane_length,
    )


def emit_dataset_load(
    builder: BrainfuckBuilder,
    layout: DatasetLayout,
    input_bytes: int,
) -> tuple[list[int], int]:
    """Read a non-NUL dataset and count C-trimmed nonempty documents."""
    raw = layout.raw.start
    lane = layout.lane
    document_count = [lane(0), lane(1)]
    line_has_non_cr = lane(2)
    scratch_start = lane(
        TRAVELING_STATE_LANES + TRAVELING_CONTROL_LANES
    )
    pool = StridedScratchPool(
        scratch_start,
        layout.lane_length,
        TRAVELING_SCRATCH_LANES,
    )
    ops = BFOperations(builder, pool)

    builder.move_to(raw)
    builder.emit(",[")
    with ops.scratch(3) as flags:
        is_lf, not_lf, active = flags
        ops.byte_equal_constant(raw, 10, is_lf)
        ops.is_zero(is_lf, not_lf)
        ops.nonzero(is_lf, active)

        def finish_line(program: BrainfuckBuilder) -> None:
            ops.nonzero(line_has_non_cr, not_lf)

            def accept(inner: BrainfuckBuilder) -> None:
                ops.increment_word(document_count)

            program.if_nonzero_once(not_lf, accept)
            program.set_byte(line_has_non_cr, 0)

        builder.if_nonzero_once(active, finish_line)

        def consume_character(program: BrainfuckBuilder) -> None:
            ops.byte_equal_constant(raw, 13, is_lf)
            ops.is_zero(is_lf, active)

            def note_non_cr(inner: BrainfuckBuilder) -> None:
                inner.set_byte(line_has_non_cr, 1)

            program.if_nonzero_once(active, note_non_cr)

        builder.if_nonzero_once(not_lf, consume_character)

    ops.copy_word(document_count, [document_count[0] + 1, document_count[1] + 1])
    ops.copy_byte(line_has_non_cr, line_has_non_cr + 1)
    builder.move_to(raw + 1)
    builder.emit(",]")

    # The input target verifies the exact byte count and rejects NUL. At
    # runtime the traveling loop therefore exits on this known EOF cell.
    builder.pointer = raw + input_bytes
    return (
        [document_count[0] + input_bytes, document_count[1] + input_bytes],
        line_has_non_cr + input_bytes,
    )


def emit_normalized_dataset(
    builder: BrainfuckBuilder,
    layout: DatasetLayout,
    input_bytes: int,
) -> None:
    """Emit C-trimmed, nonempty documents separated by NUL bytes."""
    raw = layout.raw.start
    lane = layout.lane
    pending_cr = lane(0)
    emitted_any = lane(1)
    controls = lane(TRAVELING_STATE_LANES)
    scratch_start = lane(
        TRAVELING_STATE_LANES + TRAVELING_CONTROL_LANES
    )
    pool = StridedScratchPool(
        scratch_start,
        layout.lane_length,
        TRAVELING_SCRATCH_LANES,
    )
    ops = BFOperations(builder, pool)
    builder.set_byte(pending_cr, 0)
    builder.set_byte(emitted_any, 0)

    builder.move_to(controls)
    for _ in range(input_bytes):
        builder.emit("+>")
        builder.pointer += 1
    sentinel = controls + input_bytes
    builder.move_to(controls)
    builder.emit("[")
    builder.clear_here()
    with ops.scratch(3) as flags:
        is_lf, not_lf, active = flags
        ops.byte_equal_constant(raw, 10, is_lf)
        ops.is_zero(is_lf, not_lf)
        ops.nonzero(is_lf, active)

        def finish_line(program: BrainfuckBuilder) -> None:
            program.set_byte(pending_cr, 0)
            ops.nonzero(emitted_any, not_lf)

            def terminate(inner: BrainfuckBuilder) -> None:
                inner.move_to(not_lf)
                inner.emit(".")
                inner.set_byte(emitted_any, 0)
                inner.move_to(not_lf)

            program.if_nonzero_once(not_lf, terminate)

        builder.if_nonzero_once(active, finish_line)

        def consume_character(program: BrainfuckBuilder) -> None:
            ops.byte_equal_constant(raw, 13, is_lf)
            ops.is_zero(is_lf, active)

            def defer_cr(inner: BrainfuckBuilder) -> None:
                inner.move_to(pending_cr)
                inner.emit("+")
                inner.move_to(is_lf)

            program.if_nonzero_once(is_lf, defer_cr)

            def emit_character(inner: BrainfuckBuilder) -> None:
                inner.set_byte(is_lf, 13)
                inner.move_to(pending_cr)
                inner.emit("[")
                inner.emit("-")
                inner.move_to(is_lf)
                inner.emit(".")
                inner.move_to(pending_cr)
                inner.emit("]")
                inner.move_to(raw)
                inner.emit(".")
                inner.set_byte(emitted_any, 1)
                inner.move_to(active)

            program.if_nonzero_once(active, emit_character)

        builder.if_nonzero_once(not_lf, consume_character)

    ops.copy_byte(pending_cr, pending_cr + 1)
    ops.copy_byte(emitted_any, emitted_any + 1)
    builder.move_to(controls + 1)
    builder.emit("]")
    builder.pointer = sentinel

    final_emitted = emitted_any + input_bytes
    fixed_ops = BFOperations(
        builder,
        LinearScratchPool(layout.fixed_scratch.start, layout.fixed_scratch.length),
    )
    with fixed_ops.scratch() as active_cell:
        fixed_ops.nonzero(final_emitted, active_cell[0])

        def terminate_final(program: BrainfuckBuilder) -> None:
            program.move_to(active_cell[0])
            program.emit(".")

        builder.if_nonzero_once(active_cell[0], terminate_final)


def emit_document_shuffle(
    builder: BrainfuckBuilder,
    layout: DatasetLayout,
    documents: int,
) -> list[int]:
    """Initialize and shuffle u16 document indices from RNG seed 42."""
    if layout.document_order is None or layout.shuffle_lane_length is None:
        raise ValueError("shuffle workspace is absent from dataset layout")
    if SHUFFLE_SCRATCH_LANE >= SHUFFLE_LANES:
        raise AssertionError("invalid shuffle scratch geometry")
    order = layout.document_order.start
    lane_length = layout.shuffle_lane_length
    record_offset = 2 * (documents - 1)

    def lane(index: int, offset: int = record_offset) -> int:
        return layout.traveling.start + index * lane_length + offset

    outer_control = lane(0)
    rng_state = [lane(index) for index in range(1, 9)]
    index_word = [lane(9), lane(10)]
    selected = [lane(11), lane(12)]
    backward = [lane(index) for index in range(13, 17)]
    forward = [lane(index) for index in range(17, 21)]
    carried = [lane(21), lane(22)]
    backward_control = lane(23)
    forward_control = lane(24)
    scratch_start = lane(SHUFFLE_SCRATCH_LANE)
    scratch_lanes = SHUFFLE_LANES - SHUFFLE_SCRATCH_LANE
    ops = BFOperations(
        builder,
        StridedScratchPool(scratch_start, lane_length, scratch_lanes),
    )

    for document in range(documents):
        builder.move_to(order + 2 * document)
        builder.set_here(document & 0xFF)
        builder.move_to(order + 2 * document + 1)
        builder.set_here(document >> 8)
    builder.move_to(lane(0, 0))
    builder.set_here(0)
    for document in range(1, documents):
        builder.move_to(lane(0, 2 * document))
        builder.set_here(1)
    builder.move_to(scratch_start)
    ops.set_word(rng_state, 42)
    ops.set_word(index_word, documents - 1)
    builder.move_to(outer_control)
    builder.emit("[")
    builder.clear_here()
    builder.move_to(scratch_start)
    ops.xorshift64(rng_state, rng_state)
    ops.copy_word(index_word, selected)
    ops.increment_word(selected)
    ops.unsigned_remainder_u16(rng_state, selected, selected)
    ops.word_sub(index_word, selected, backward[:2])

    def split_nibbles(source: int, low: int, high: int) -> None:
        ops.copy_byte(source, high)
        for _ in range(4):
            ops.shift_right_one([high], [high], arithmetic=False)
        ops.copy_byte(high, selected[0])
        for _ in range(4):
            ops.shift_left_one([selected[0]], [selected[0]])
        ops.byte_difference(source, selected[0], selected[1])
        ops.copy_byte(selected[1], low)

    split_nibbles(backward[0], backward[0], backward[2])
    split_nibbles(backward[1], backward[1], backward[3])
    ops.copy_word(backward, forward)
    ops.copy_word(
        [order + record_offset, order + record_offset + 1],
        carried,
    )
    ops.set_word(selected, 1)
    levels = (
        (backward[0], forward[0], 1),
        (backward[2], forward[2], 16),
        (backward[1], forward[1], 256),
        (backward[3], forward[3], 4096),
    )
    levels = tuple(
        level for level in levels if level[2] < documents
    )

    def shifted_ops(offset: int) -> BFOperations:
        return BFOperations(
            builder,
            StridedScratchPool(
                scratch_start + offset,
                lane_length,
                scratch_lanes,
            ),
        )

    offset = 0
    for backward_digit, _, record_stride in reversed(levels):
        cell_stride = 2 * record_stride
        current_ops = shifted_ops(offset)
        current_digit = backward_digit + offset
        current_control = backward_control + offset
        builder.move_to(scratch_start + offset)
        current_ops.nonzero(current_digit, current_control)
        builder.move_to(current_control)
        builder.emit("[")
        builder.clear_here()
        builder.move_to(current_digit)
        builder.emit("-")
        builder.move_to(scratch_start + offset)
        for values in (backward, forward, carried, selected):
            current_ops.copy_word(
                [cell + offset for cell in values],
                [cell + offset - cell_stride for cell in values],
            )
        current_ops.nonzero(
            current_digit, current_control - cell_stride
        )
        builder.move_to(current_control - cell_stride)
        builder.emit("]")
        offset -= cell_stride

    current_ops = shifted_ops(offset)
    current_order = [
        order + record_offset + offset,
        order + record_offset + offset + 1,
    ]
    current_backward = [cell + offset for cell in backward]
    current_forward = [cell + offset for cell in forward]
    current_carried = [cell + offset for cell in carried]
    current_selected = [cell + offset for cell in selected]
    builder.move_to(scratch_start + offset)
    current_ops.copy_word(current_order, current_backward[:2])
    current_ops.copy_word(current_carried, current_order)
    current_ops.copy_word(current_backward[:2], current_carried)
    current_ops.set_word(current_selected, 1)

    for _, forward_digit, record_stride in levels:
        cell_stride = 2 * record_stride
        current_ops = shifted_ops(offset)
        current_digit = forward_digit + offset
        current_control = forward_control + offset
        builder.move_to(scratch_start + offset)
        current_ops.nonzero(current_digit, current_control)
        builder.move_to(current_control)
        builder.emit("[")
        builder.clear_here()
        builder.move_to(current_digit)
        builder.emit("-")
        builder.move_to(scratch_start + offset)
        for values in (forward, carried, selected):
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

    if offset != 0:
        raise AssertionError("shuffle traveling offset did not return")

    builder.move_to(scratch_start)
    ops.copy_word(
        carried,
        [order + record_offset, order + record_offset + 1],
    )
    ops.word_sub(index_word, selected, index_word)
    ops.copy_word(rng_state, [cell - 2 for cell in rng_state])
    ops.copy_word(index_word, [cell - 2 for cell in index_word])
    builder.move_to(outer_control - 2)
    builder.emit("]")
    builder.pointer = lane(0, 0)
    return [lane(index, 0) for index in range(1, 9)]


def _emit_byte_equal_constant(
    builder: BrainfuckBuilder,
    source: int,
    value: int,
    output: int,
    work: int,
    temporary: int,
) -> None:
    """Compare one traveling byte without allocating another scratch lane."""
    anchor = builder.pointer
    builder.move_to(work)
    builder.copy_byte(source, work, temporary)
    builder.move_to(work)
    value &= 0xFF
    if value <= 128:
        builder.emit("-" * value)
    else:
        builder.emit("+" * (256 - value))
    builder.set_byte(output, 1)
    builder.move_to(work)
    builder.emit("[")
    builder.clear_here()
    builder.move_to(output)
    builder.clear_here()
    builder.move_to(work)
    builder.emit("]")
    builder.move_to(anchor)


def _initialize_traveling_control(
    builder: BrainfuckBuilder,
    control: int,
    input_bytes: int,
) -> None:
    """Set exactly input_bytes traveling markers and clear the sentinel."""
    builder.move_to(control)
    for _ in range(input_bytes):
        builder.set_here(1)
        builder.move_to(builder.pointer + 1)
    builder.clear_here()
    builder.move_to(control)


def _scan_tokenizer_group(
    builder: BrainfuckBuilder,
    layout: DatasetLayout,
    input_bytes: int,
    candidates: tuple[int, ...],
) -> None:
    """Record presence for a compile-time group of retained non-CR bytes."""
    if not candidates or len(candidates) > TOKENIZER_GROUP_SIZE:
        raise ValueError("invalid tokenizer candidate group")
    if layout.tokenizer_seen is None:
        raise ValueError("tokenizer presence map is absent")
    raw = layout.raw.start
    found = [layout.lane(index) for index in range(len(candidates))]
    control = layout.lane(len(candidates))
    work = layout.lane(len(candidates) + 1)
    temporary = layout.lane(len(candidates) + 2)
    equal = layout.lane(len(candidates) + 3)
    if len(candidates) + 4 > (
        TRAVELING_STATE_LANES
        + TRAVELING_CONTROL_LANES
        + TRAVELING_SCRATCH_LANES
    ):
        raise AssertionError("tokenizer group exceeds traveling workspace")

    builder.move_to(found[0])
    for cell in found:
        builder.move_to(cell)
        builder.clear_here()
    _initialize_traveling_control(builder, control, input_bytes)
    builder.move_to(control)
    builder.emit("[")
    builder.clear_here()
    for candidate, state in zip(candidates, found, strict=True):
        _emit_byte_equal_constant(
            builder,
            raw,
            candidate,
            equal,
            work,
            temporary,
        )

        def mark_seen(
            program: BrainfuckBuilder,
            target: int = state,
        ) -> None:
            program.set_byte(target, 1)

        builder.if_nonzero_once(equal, mark_seen)
    builder.move_to(found[0])
    for cell in found:
        builder.move_to(cell)
        builder.move_byte(cell, cell + 1)
    builder.move_to(control + 1)
    builder.emit("]")
    builder.pointer = control + input_bytes

    transfer_temporary = layout.fixed_scratch.start
    for candidate, state in zip(candidates, found, strict=True):
        builder.move_to(state + input_bytes)
        builder.copy_byte(
            state + input_bytes,
            layout.tokenizer_seen.start + candidate,
            transfer_temporary,
        )


def _scan_retained_cr(
    builder: BrainfuckBuilder,
    layout: DatasetLayout,
    input_bytes: int,
) -> None:
    """Mark CR only when C line trimming would retain one."""
    if layout.tokenizer_seen is None:
        raise ValueError("tokenizer presence map is absent")
    raw = layout.raw.start
    found = layout.lane(0)
    pending = layout.lane(1)
    control = layout.lane(2)
    work = layout.lane(3)
    temporary = layout.lane(4)
    flag = layout.lane(5)
    other = layout.lane(6)
    builder.move_to(found)
    builder.clear_here()
    builder.move_to(pending)
    builder.clear_here()
    _initialize_traveling_control(builder, control, input_bytes)
    builder.move_to(control)
    builder.emit("[")
    builder.clear_here()

    _emit_byte_equal_constant(builder, raw, 13, flag, work, temporary)

    def defer_cr(program: BrainfuckBuilder) -> None:
        program.set_byte(pending, 1)

    builder.if_nonzero_once(flag, defer_cr)
    _emit_byte_equal_constant(builder, raw, 10, flag, work, temporary)

    def trim_pending(program: BrainfuckBuilder) -> None:
        program.set_byte(pending, 0)

    builder.if_nonzero_once(flag, trim_pending)

    builder.set_byte(other, 1)
    for excluded in (13, 10):
        _emit_byte_equal_constant(
            builder,
            raw,
            excluded,
            flag,
            work,
            temporary,
        )

        def exclude(program: BrainfuckBuilder) -> None:
            program.set_byte(other, 0)

        builder.if_nonzero_once(flag, exclude)

    def retain_pending(program: BrainfuckBuilder) -> None:
        def mark_seen(inner: BrainfuckBuilder) -> None:
            inner.set_byte(found, 1)

        program.if_nonzero_once(pending, mark_seen)

    builder.if_nonzero_once(other, retain_pending)
    builder.move_to(found)
    builder.move_byte(found, found + 1)
    builder.move_to(pending)
    builder.move_byte(pending, pending + 1)
    builder.move_to(control + 1)
    builder.emit("]")
    builder.pointer = control + input_bytes
    builder.move_to(found + input_bytes)
    builder.copy_byte(
        found + input_bytes,
        layout.tokenizer_seen.start + 13,
        layout.fixed_scratch.start,
    )


def emit_tokenizer(
    builder: BrainfuckBuilder,
    layout: DatasetLayout,
    input_bytes: int,
) -> list[int]:
    """Construct the sorted non-NUL byte tokenizer and persistent config."""
    if layout.tokenizer_seen is None or layout.tokenizer_config is None:
        raise ValueError("tokenizer regions are absent")
    for offset in range(layout.tokenizer_seen.length):
        builder.move_to(layout.tokenizer_seen.start + offset)
        builder.clear_here()

    ordinary = tuple(
        value for value in range(1, 256) if value not in (10, 13)
    )
    for offset in range(0, len(ordinary), TOKENIZER_GROUP_SIZE):
        _scan_tokenizer_group(
            builder,
            layout,
            input_bytes,
            ordinary[offset : offset + TOKENIZER_GROUP_SIZE],
        )
    _scan_retained_cr(builder, layout, input_bytes)

    count = [
        layout.tokenizer_config.start,
        layout.tokenizer_config.start + 1,
    ]
    vocab_size = [
        layout.tokenizer_config.start + 2,
        layout.tokenizer_config.start + 3,
    ]
    ops = BFOperations(
        builder,
        LinearScratchPool(
            layout.fixed_scratch.start,
            layout.fixed_scratch.length,
        ),
    )
    builder.move_to(layout.fixed_scratch.start)
    ops.clear_word(count)
    with ops.scratch() as active_cell:
        active = active_cell[0]
        for candidate in range(1, 256):
            ops.nonzero(layout.tokenizer_seen.start + candidate, active)

            def count_candidate(program: BrainfuckBuilder) -> None:
                ops.increment_word(count)

            builder.if_nonzero_once(active, count_candidate)
    ops.copy_word(count, vocab_size)
    ops.increment_word(vocab_size)
    return count


def emit_tokenizer_diagnostic(
    builder: BrainfuckBuilder,
    layout: DatasetLayout,
    count: list[int],
) -> None:
    """Emit BFTK, num_uchars, BOS, and the sorted runtime vocabulary."""
    if layout.tokenizer_seen is None:
        raise ValueError("tokenizer presence map is absent")
    builder.print_constant(b"BFTK", layout.output_byte.start)
    for _ in range(2):
        for cell in count:
            builder.move_to(cell)
            builder.emit(".")
    ops = BFOperations(
        builder,
        LinearScratchPool(
            layout.fixed_scratch.start,
            layout.fixed_scratch.length,
        ),
    )
    with ops.scratch() as active_cell:
        active = active_cell[0]
        for candidate in range(1, 256):
            ops.nonzero(layout.tokenizer_seen.start + candidate, active)

            def print_candidate(
                program: BrainfuckBuilder,
                value: int = candidate,
            ) -> None:
                program.set_byte(layout.output_byte.start, value)
                program.move_to(layout.output_byte.start)
                program.emit(".")
                program.move_to(active)

            builder.if_nonzero_once(active, print_candidate)


def generate_shuffle_diagnostic(
    output: Path,
    map_path: Path | None,
    input_bytes: int,
    expected_documents: int,
) -> tuple[int, str]:
    layout = dataset_layout(input_bytes, expected_documents)
    builder = BrainfuckBuilder(direct_output=output)
    try:
        document_count, final_line_has_non_cr = emit_dataset_load(
            builder, layout, input_bytes
        )
        fixed_ops = BFOperations(
            builder,
            LinearScratchPool(
                layout.fixed_scratch.start,
                layout.fixed_scratch.length,
            ),
        )
        with fixed_ops.scratch() as active_cell:
            fixed_ops.nonzero(final_line_has_non_cr, active_cell[0])

            def accept_final(program: BrainfuckBuilder) -> None:
                fixed_ops.increment_word(document_count)

            builder.if_nonzero_once(active_cell[0], accept_final)

        with fixed_ops.scratch(2) as expected:
            fixed_ops.set_word(expected, expected_documents)
            fixed_ops.word_equal(
                document_count, expected, layout.valid.start
            )
            fixed_ops.is_zero(layout.valid.start, layout.invalid.start)

        def emit_valid(program: BrainfuckBuilder) -> None:
            rng_state = emit_document_shuffle(
                program, layout, expected_documents
            )
            program.print_constant(b"BFSH", layout.output_byte.start)
            with fixed_ops.scratch(2) as count_word:
                fixed_ops.set_word(count_word, expected_documents)
                for cell in count_word:
                    program.move_to(cell)
                    program.emit(".")
            for cell in rng_state:
                program.move_to(cell)
                program.emit(".")
            assert layout.document_order is not None
            for offset in range(layout.document_order.length):
                program.move_to(layout.document_order.start + offset)
                program.emit(".")
            program.move_to(layout.valid.start)

        builder.if_nonzero_once(layout.valid.start, emit_valid)

        def emit_invalid(program: BrainfuckBuilder) -> None:
            program.print_constant(
                b"DATASET_ERROR\n", layout.output_byte.start
            )

        builder.if_nonzero_once(layout.invalid.start, emit_invalid)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(
            layout.tape.render_map("Phase 2 document shuffle tape map"),
            encoding="utf-8",
        )
    return output.stat().st_size, sha256(output)


def generate_tokenizer_diagnostic(
    output: Path,
    map_path: Path | None,
    input_bytes: int,
    expected_documents: int,
) -> tuple[int, str]:
    layout = dataset_layout(input_bytes, tokenizer=True)
    builder = BrainfuckBuilder(direct_output=output)
    try:
        document_count, final_line_has_non_cr = emit_dataset_load(
            builder, layout, input_bytes
        )
        fixed_ops = BFOperations(
            builder,
            LinearScratchPool(
                layout.fixed_scratch.start,
                layout.fixed_scratch.length,
            ),
        )
        with fixed_ops.scratch() as active_cell:
            fixed_ops.nonzero(final_line_has_non_cr, active_cell[0])

            def accept_final(program: BrainfuckBuilder) -> None:
                fixed_ops.increment_word(document_count)

            builder.if_nonzero_once(active_cell[0], accept_final)

        with fixed_ops.scratch(2) as expected:
            fixed_ops.set_word(expected, expected_documents)
            fixed_ops.word_equal(
                document_count, expected, layout.valid.start
            )
            fixed_ops.is_zero(layout.valid.start, layout.invalid.start)

        def emit_valid(program: BrainfuckBuilder) -> None:
            count = emit_tokenizer(program, layout, input_bytes)
            emit_tokenizer_diagnostic(program, layout, count)
            program.move_to(layout.valid.start)

        builder.if_nonzero_once(layout.valid.start, emit_valid)

        def emit_invalid(program: BrainfuckBuilder) -> None:
            program.print_constant(
                b"DATASET_ERROR\n", layout.output_byte.start
            )

        builder.if_nonzero_once(layout.invalid.start, emit_invalid)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(
            layout.tape.render_map("Phase 2 tokenizer tape map"),
            encoding="utf-8",
        )
    return output.stat().st_size, sha256(output)


def generate_dataset_diagnostic(
    output: Path,
    map_path: Path | None,
    input_bytes: int,
    expected_documents: int,
) -> tuple[int, str]:
    if not 1 <= expected_documents <= 65_535:
        raise ValueError("expected document count must fit in u16")
    layout = dataset_layout(input_bytes)
    builder = BrainfuckBuilder(direct_output=output)
    try:
        document_count, final_line_has_non_cr = emit_dataset_load(
            builder, layout, input_bytes
        )
        fixed_ops = BFOperations(
            builder,
            LinearScratchPool(
                layout.fixed_scratch.start,
                layout.fixed_scratch.length,
            ),
        )
        with fixed_ops.scratch() as active_cell:
            fixed_ops.nonzero(final_line_has_non_cr, active_cell[0])

            def accept_final(program: BrainfuckBuilder) -> None:
                fixed_ops.increment_word(document_count)

            builder.if_nonzero_once(active_cell[0], accept_final)

        with fixed_ops.scratch(4) as cells:
            expected = cells[:2]
            zero_word = cells[2:4]
            fixed_ops.set_word(expected, expected_documents)
            fixed_ops.word_equal(document_count, expected, layout.valid.start)
            fixed_ops.is_zero(layout.valid.start, layout.invalid.start)
            fixed_ops.clear_word(zero_word)

            def emit_valid(program: BrainfuckBuilder) -> None:
                program.print_constant(b"BFD2", layout.output_byte.start)
                for cell in (*document_count, *zero_word):
                    program.move_to(cell)
                    program.emit(".")
                emit_normalized_dataset(program, layout, input_bytes)
                program.move_to(layout.valid.start)

            builder.if_nonzero_once(layout.valid.start, emit_valid)

            def emit_invalid(program: BrainfuckBuilder) -> None:
                program.print_constant(
                    b"DATASET_ERROR\n", layout.output_byte.start
                )

            builder.if_nonzero_once(layout.invalid.start, emit_invalid)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(
            layout.tape.render_map("Phase 2 dataset diagnostic tape map"),
            encoding="utf-8",
        )
    digest = sha256(output)
    return output.stat().st_size, digest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("dataset", "shuffle", "tokenizer"),
        default="dataset",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--input-bytes", type=int, default=DATASET_BYTES)
    parser.add_argument(
        "--expected-docs", type=int, default=DATASET_DOCUMENTS
    )
    arguments = parser.parse_args()
    generator = {
        "dataset": generate_dataset_diagnostic,
        "shuffle": generate_shuffle_diagnostic,
        "tokenizer": generate_tokenizer_diagnostic,
    }[arguments.mode]
    size, digest = generator(
        arguments.output,
        arguments.map,
        arguments.input_bytes,
        arguments.expected_docs,
    )
    print(f"generated={arguments.output} bytes={size}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
