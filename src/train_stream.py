#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Brainfuck-resident formatting for the Phase 2 BFT1 output stream."""

from __future__ import annotations

from collections.abc import Sequence

from bfgen import BrainfuckBuilder
from bfops import BFOperations, Word


BFT1_MAGIC = b"BFT1"
TRANSCRIPT_RECORD = 1
WIDE_CHECKPOINT_RECORD = 2
F12_CHECKPOINT_RECORD = 3
END_RECORD = 255
CHECKPOINT_BYTES = 115_576
TRAINING_PREAMBLE = (
    b"=== MicroGPT Integer-Only (Q16.48 Fixed-Point) ===\n"
    b"Pi = 3.141592653589782\n"
    b"num docs: 32033\n"
    b"vocab size: 27\n"
    b"num params: 14272\n"
)
POST_CHECKPOINT_PREAMBLE = b"saved model_trained.mgw\n\n--- inference ---\n"
LOSS_PREFIX = b"step "
LOSS_MIDDLE = b" / 5000 | loss "
LOSS_SUFFIX = b"\n"
LOSS_FIXED_BYTES = len(LOSS_PREFIX) + len(LOSS_MIDDLE) + len(LOSS_SUFFIX)
SAMPLE_PREFIX = b"sample "
SAMPLE_MIDDLE = b": "
SAMPLE_SUFFIX = b"\n"
SAMPLE_FIXED_BYTES = (
    len(SAMPLE_PREFIX) + 2 + len(SAMPLE_MIDDLE) + len(SAMPLE_SUFFIX)
)


def emit_stream_magic(builder: BrainfuckBuilder, output_cell: int) -> None:
    """Begin the one legal Phase 2 training record stream."""
    builder.print_constant(BFT1_MAGIC, output_cell)


def emit_record_header(
    builder: BrainfuckBuilder,
    record_type: int,
    length: Word,
    output_cell: int,
) -> None:
    """Emit a record type and its runtime little-endian u32 length."""
    if not 0 <= record_type <= 255 or len(length) != 4:
        raise ValueError("invalid BFT1 record header")
    anchor = builder.pointer
    builder.set_byte(output_cell, record_type)
    builder.move_to(output_cell)
    builder.emit(".")
    for cell in length:
        builder.move_to(cell)
        builder.emit(".")
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("BFT1 header changed its generation anchor")


def emit_stream_end(builder: BrainfuckBuilder, output_cell: int) -> None:
    """Emit the unique zero-length type-255 terminator."""
    builder.print_constant(bytes((END_RECORD, 0, 0, 0, 0)), output_cell)


def emit_checkpoint_header(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    record_type: int,
    length: Word,
    output_cell: int,
) -> None:
    """Emit one normative wide or F12 checkpoint record header."""
    if record_type not in (WIDE_CHECKPOINT_RECORD, F12_CHECKPOINT_RECORD):
        raise ValueError("invalid checkpoint record type")
    if len(length) != 4:
        raise ValueError("checkpoint record length must be u32")
    operations.set_word(length, CHECKPOINT_BYTES)
    emit_record_header(builder, record_type, length, output_cell)


def emit_constant_transcript_record(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    payload: bytes,
    length: Word,
    output_cell: int,
) -> None:
    """Emit one nonempty compile-time transcript chunk with exact framing."""
    if not payload or len(payload) > 0xFFFFFFFF:
        raise ValueError("invalid constant transcript payload")
    if len(length) != 4:
        raise ValueError("transcript record length must be u32")
    anchor = builder.pointer
    operations.set_word(length, len(payload))
    emit_record_header(builder, TRANSCRIPT_RECORD, length, output_cell)
    builder.print_constant(payload, output_cell)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("constant transcript record changed its anchor")


def emit_runtime_prefix(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    length: int,
    buffer: Sequence[int],
) -> None:
    """Emit exactly the runtime-selected prefix of a fixed byte buffer."""
    if not buffer:
        raise ValueError("runtime output buffer must be nonempty")
    anchor = builder.pointer
    with operations.scratch() as cells:
        match = cells[0]
        for count in range(len(buffer) + 1):
            operations.byte_equal_constant(length, count, match)

            def emit_selected(
                program: BrainfuckBuilder,
                selected_count: int = count,
            ) -> None:
                for cell in buffer[:selected_count]:
                    program.move_to(cell)
                    program.emit(".")
                program.move_to(match)

            builder.if_nonzero_once(match, emit_selected)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("runtime prefix changed its generation anchor")


def emit_right_aligned_decimal(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    length: int,
    digits: Sequence[int],
    width: int,
    output_cell: int,
) -> None:
    """Emit a runtime decimal prefix right-aligned to a fixed width."""
    if width <= 0 or len(digits) < width:
        raise ValueError("invalid right-aligned decimal width")
    anchor = builder.pointer
    with operations.scratch() as cells:
        match = cells[0]
        for count in range(1, width + 1):
            operations.byte_equal_constant(length, count, match)

            def emit_selected(
                program: BrainfuckBuilder,
                selected_count: int = count,
            ) -> None:
                program.print_constant(
                    b" " * (width - selected_count), output_cell
                )
                for cell in digits[:selected_count]:
                    program.move_to(cell)
                    program.emit(".")
                program.move_to(match)

            builder.if_nonzero_once(match, emit_selected)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("right-aligned decimal changed its anchor")


def emit_loss_record(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    step: Word,
    loss: Word,
    output_cell: int,
    step_length: int,
    step_digits: Sequence[int],
    loss_length: int,
    loss_text: Sequence[int],
    record_length: Word,
) -> None:
    """Emit one exact BFT1 type-1 `step ... | loss ...` record."""
    if len(step) != 8 or len(loss) != 8:
        raise ValueError("training step and loss must be 64-bit words")
    if len(step_digits) < 20 or len(loss_text) < 11:
        raise ValueError("training text buffers are too short")
    if len(record_length) != 4:
        raise ValueError("BFT1 record length must be u32")

    anchor = builder.pointer
    operations.format_unsigned_decimal(step, step_length, step_digits)
    operations.format_loss4(loss, loss_length, loss_text)
    operations.clear_word(record_length)
    builder.set_byte(record_length[0], LOSS_FIXED_BYTES + 4)
    operations.copy_add_byte(loss_length, record_length[0])

    emit_record_header(
        builder, TRANSCRIPT_RECORD, record_length, output_cell
    )
    builder.print_constant(LOSS_PREFIX, output_cell)
    emit_right_aligned_decimal(
        builder,
        operations,
        step_length,
        step_digits,
        4,
        output_cell,
    )
    builder.print_constant(LOSS_MIDDLE, output_cell)
    emit_runtime_prefix(builder, operations, loss_length, loss_text)
    builder.print_constant(LOSS_SUFFIX, output_cell)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("loss record changed its generation anchor")


def emit_sample_record(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    sample_index: Word,
    name_length: int,
    name: Sequence[int],
    output_cell: int,
    index_length: int,
    index_digits: Sequence[int],
    record_length: Word,
) -> None:
    """Emit one exact BFT1 type-1 `sample %2d: NAME` record."""
    if len(sample_index) != 8:
        raise ValueError("sample index must be a 64-bit word")
    if not name or len(name) > 8:
        raise ValueError("sample buffer must contain one through eight bytes")
    if len(index_digits) < 20:
        raise ValueError("sample-index digit buffer is too short")
    if len(record_length) != 4:
        raise ValueError("BFT1 record length must be u32")

    anchor = builder.pointer
    operations.format_unsigned_decimal(
        sample_index, index_length, index_digits
    )
    operations.clear_word(record_length)
    builder.set_byte(record_length[0], SAMPLE_FIXED_BYTES)
    operations.copy_add_byte(name_length, record_length[0])

    emit_record_header(
        builder, TRANSCRIPT_RECORD, record_length, output_cell
    )
    builder.print_constant(SAMPLE_PREFIX, output_cell)
    emit_right_aligned_decimal(
        builder,
        operations,
        index_length,
        index_digits,
        2,
        output_cell,
    )
    builder.print_constant(SAMPLE_MIDDLE, output_cell)
    emit_runtime_prefix(builder, operations, name_length, name)
    builder.print_constant(SAMPLE_SUFFIX, output_cell)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("sample record changed its generation anchor")
