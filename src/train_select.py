#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Runtime shuffled-document selection and tokenization for Phase 2."""

from __future__ import annotations

from dataclasses import dataclass

from bfgen import BrainfuckBuilder
from bfops import BFOperations, Word
from layout import Region


SELECT_LANES = 16
BLOCK_SIZE = 8


@dataclass(frozen=True)
class SelectionWorkspace:
    """Sixteen traveling lanes spanning the exact dataset byte count."""

    region: Region
    input_bytes: int

    @property
    def lane_length(self) -> int:
        return self.input_bytes + 1

    def lane(self, index: int, offset: int = 0) -> int:
        if not 0 <= index < SELECT_LANES:
            raise ValueError("selection lane index is out of range")
        return self.region.start + index * self.lane_length + offset

    def validate(self) -> None:
        if self.input_bytes <= 0:
            raise ValueError("selection input must be nonempty")
        if self.region.length != SELECT_LANES * self.lane_length:
            raise ValueError("invalid document-selection workspace")


def _byte_equal_constant(
    builder: BrainfuckBuilder,
    source: int,
    value: int,
    output: int,
    work: int,
    temporary: int,
) -> None:
    """Compare a traveling byte using exactly three explicit scratch cells."""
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


def _word_is_zero(
    builder: BrainfuckBuilder,
    source: Word,
    output: int,
    work: int,
    temporary: int,
) -> None:
    """Set an explicit traveling flag iff every source byte is zero."""
    anchor = builder.pointer
    builder.move_to(work)
    builder.set_byte(output, 1)
    for byte in source:
        builder.copy_byte(byte, work, temporary)

        def reject(program: BrainfuckBuilder) -> None:
            program.set_byte(output, 0)
            program.move_to(work)

        builder.if_nonzero_once(work, reject)
    builder.move_to(anchor)


def _word_nonzero(
    builder: BrainfuckBuilder,
    source: Word,
    output: int,
    work: int,
    temporary: int,
) -> None:
    """Set an explicit traveling flag iff any source byte is nonzero."""
    anchor = builder.pointer
    builder.move_to(work)
    builder.set_byte(output, 0)
    for byte in source:
        builder.copy_byte(byte, work, temporary)

        def accept(program: BrainfuckBuilder) -> None:
            program.set_byte(output, 1)
            program.move_to(work)

        builder.if_nonzero_once(work, accept)
    builder.move_to(anchor)


def _emit_char_to_id(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    character: int,
    tokenizer_seen: Region,
    output: int,
) -> None:
    """Map one byte through the runtime sorted tokenizer presence table."""
    if tokenizer_seen.length != 256:
        raise ValueError("tokenizer presence map must have 256 bytes")
    anchor = builder.pointer
    with operations.scratch(4) as cells:
        token_id, present, equal, local_character = cells
        builder.move_to(token_id)
        builder.set_byte(token_id, 0)
        builder.set_byte(output, 0)
        operations.copy_byte(character, local_character)
        for candidate in range(1, 256):
            operations.nonzero(tokenizer_seen.start + candidate, present)

            def consider(
                program: BrainfuckBuilder,
                value: int = candidate,
            ) -> None:
                operations.byte_equal_constant(
                    local_character, value, equal
                )

                def select(inner: BrainfuckBuilder) -> None:
                    operations.copy_byte(token_id, output)

                program.if_nonzero_once(equal, select)
                program.move_to(token_id)
                program.emit("+")
                program.move_to(present)

            builder.if_nonzero_once(present, consider)
    builder.move_to(anchor)


def emit_select_document(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    raw: Region,
    target_index: Word,
    tokenizer_seen: Region,
    bos: int,
    selected_out: int,
    positions: int,
    tokens: Region,
    workspace: SelectionWorkspace,
) -> int:
    """Select one runtime-indexed pinned document and emit its token record.

    The pinned input is LF-separated, has no empty records or CR bytes, and
    ends with an unterminated nonempty record. The preceding dataset gate
    verifies that exact corpus before this operation is reached.
    """
    workspace.validate()
    if raw.length != workspace.input_bytes + 1:
        raise ValueError("selection raw region must include one EOF cell")
    if len(target_index) != 2:
        raise ValueError("document index must be u16")
    if tokens.length != BLOCK_SIZE + 1:
        raise ValueError("training token buffer must contain nine bytes")
    if tokenizer_seen.length != 256:
        raise ValueError("tokenizer presence map must have 256 bytes")

    anchor = builder.pointer
    control = workspace.lane(0)
    remaining = [workspace.lane(1), workspace.lane(2)]
    count = workspace.lane(3)
    characters = [workspace.lane(index) for index in range(4, 12)]
    selected = workspace.lane(12)
    equal = workspace.lane(13)
    work = workspace.lane(14)
    temporary = workspace.lane(15)

    builder.move_to(control)
    operations.copy_word(target_index, remaining)
    clear_cells = (count, *characters, selected, equal, work, temporary)
    builder.move_to(clear_cells[0])
    for cell in clear_cells:
        builder.move_to(cell)
        builder.clear_here()
    builder.move_to(control)
    for _ in range(workspace.input_bytes):
        builder.set_here(1)
        builder.move_to(builder.pointer + 1)
    builder.clear_here()

    builder.move_to(control)
    builder.emit("[")
    builder.clear_here()
    _word_is_zero(builder, [selected], control, work, temporary)

    def parse_current(program: BrainfuckBuilder) -> None:
        _byte_equal_constant(
            program,
            raw.start,
            10,
            equal,
            work,
            temporary,
        )
        program.set_byte(work, 1)

        def finish_line(inner: BrainfuckBuilder) -> None:
            inner.set_byte(work, 0)
            # The current raw LF is dead after classification and supplies a
            # fourth nested flag without another 228,146-cell lane.
            _word_is_zero(
                inner,
                remaining,
                raw.start,
                work,
                temporary,
            )

            def select_line(branch: BrainfuckBuilder) -> None:
                branch.set_byte(selected, 1)
                branch.move_to(raw.start)

            inner.if_nonzero_once(raw.start, select_line)
            _word_nonzero(
                inner,
                remaining,
                raw.start,
                work,
                temporary,
            )

            def skip_line(branch: BrainfuckBuilder) -> None:
                _byte_equal_constant(
                    branch,
                    remaining[0],
                    0,
                    selected,
                    work,
                    temporary,
                )

                def borrow(high_branch: BrainfuckBuilder) -> None:
                    high_branch.move_to(remaining[1])
                    high_branch.emit("-")
                    high_branch.move_to(selected)

                branch.if_nonzero_once(selected, borrow)
                branch.move_to(remaining[0])
                branch.emit("-")
                for cell in (count, *characters):
                    branch.set_byte(cell, 0)
                branch.move_to(raw.start)

            inner.if_nonzero_once(raw.start, skip_line)
            inner.set_byte(raw.start, 10)
            inner.move_to(equal)

        program.if_nonzero_once(equal, finish_line)

        def append_character(inner: BrainfuckBuilder) -> None:
            # Descending cases prevent the incremented count from matching a
            # second case during the same input-byte iteration.
            for offset in reversed(range(BLOCK_SIZE)):
                _byte_equal_constant(
                    inner,
                    count,
                    offset,
                    equal,
                    temporary,
                    selected,
                )

                def append(
                    branch: BrainfuckBuilder,
                    destination: int = characters[offset],
                ) -> None:
                    branch.copy_byte(raw.start, destination, temporary)
                    branch.move_to(count)
                    branch.emit("+")
                    branch.move_to(equal)

                inner.if_nonzero_once(equal, append)
            inner.move_to(work)

        program.if_nonzero_once(work, append_character)
        program.move_to(control)

    builder.if_nonzero_once(control, parse_current)
    for cell in (*remaining, count, *characters, selected):
        builder.move_byte(cell, cell + 1)
    builder.move_to(control + 1)
    builder.emit("]")
    builder.pointer = control + workspace.input_bytes

    final_remaining = [cell + workspace.input_bytes for cell in remaining]
    final_count = count + workspace.input_bytes
    final_characters = [
        cell + workspace.input_bytes for cell in characters
    ]
    final_selected = selected + workspace.input_bytes
    builder.move_to(operations.pool.start)
    with operations.scratch(3) as cells:
        zero = cells[:2]
        active = cells[2]
        operations.clear_word(zero)
        operations.word_equal(final_remaining, zero, active)

        def select_final(program: BrainfuckBuilder) -> None:
            program.set_byte(final_selected, 1)
            program.move_to(active)

        builder.if_nonzero_once(active, select_final)

    operations.copy_byte(final_selected, selected_out)
    builder.set_byte(positions, 0)
    for cell in range(tokens.start, tokens.end):
        builder.set_byte(cell, 0)
    operations.copy_byte(bos, tokens.start)
    for offset, character in enumerate(final_characters):
        _emit_char_to_id(
            builder,
            operations,
            character,
            tokenizer_seen,
            tokens.start + 1 + offset,
        )
    with operations.scratch() as active_cell:
        active = active_cell[0]
        for length in range(BLOCK_SIZE + 1):
            operations.byte_equal_constant(final_count, length, active)

            def set_geometry(
                program: BrainfuckBuilder,
                document_length: int = length,
            ) -> None:
                sequence_length = min(BLOCK_SIZE, document_length + 1)
                program.set_byte(positions, sequence_length)
                if document_length < BLOCK_SIZE:
                    operations.copy_byte(
                        bos, tokens.start + document_length + 1
                    )
                program.move_to(active)

            builder.if_nonzero_once(active, set_geometry)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("document selection changed its generation anchor")
    return selected_out
