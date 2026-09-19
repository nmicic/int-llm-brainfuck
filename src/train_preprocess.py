#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Reusable fixed-address document preprocessing for Phase 2 training."""

from __future__ import annotations

from dataclasses import dataclass

from bfgen import BrainfuckBuilder
from bfops import BFOperations
from layout import Region
from train_queue import emit_shift_left, emit_shift_right
from train_select import SelectionWorkspace, emit_select_document


TOKEN_RECORD_BYTES = 10


@dataclass(frozen=True)
class PreprocessWorkspace:
    """Fixed staging and u16 loop controls for document preprocessing."""

    selected: Region
    positions: Region
    tokens: Region
    remaining: Region
    following: Region
    one: Region
    run: Region
    invalid: Region
    all_valid: Region

    def validate(self) -> None:
        if any(
            region.length != 1
            for region in (
                self.selected,
                self.positions,
                self.run,
                self.invalid,
                self.all_valid,
            )
        ):
            raise ValueError("preprocess byte controls differ")
        if self.tokens.length != 9:
            raise ValueError("preprocess token staging must contain nine bytes")
        if any(
            region.length != 2
            for region in (self.remaining, self.following, self.one)
        ):
            raise ValueError("preprocess counters must be u16")


def emit_preprocess_records(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    raw: Region,
    order: Region,
    tokenizer_seen: Region,
    bos: int,
    records: Region,
    selection: SelectionWorkspace,
    workspace: PreprocessWorkspace,
    steps: int,
) -> int:
    """Pre-tokenize the first shuffled documents into a reversed queue."""
    workspace.validate()
    if not 1 <= steps <= 5_000:
        raise ValueError("preprocess steps must be in 1..5000")
    if order.length < 2 * steps or order.length % 2:
        raise ValueError("document-order queue is too short")
    if records.length != steps * TOKEN_RECORD_BYTES:
        raise ValueError("token-record queue geometry differs")

    anchor = builder.pointer
    builder.move_to(workspace.remaining.start)
    operations.set_word(
        list(range(workspace.remaining.start, workspace.remaining.end)),
        steps,
    )
    operations.set_word(
        list(range(workspace.one.start, workspace.one.end)), 1
    )
    builder.set_byte(workspace.all_valid.start, 1)
    builder.set_byte(workspace.run.start, 1)
    builder.move_to(workspace.run.start)
    builder.emit("[")
    builder.clear_here()

    emit_select_document(
        builder,
        operations,
        raw,
        [order.start, order.start + 1],
        tokenizer_seen,
        bos,
        workspace.selected.start,
        workspace.positions.start,
        workspace.tokens,
        selection,
    )
    operations.is_zero(workspace.selected.start, workspace.invalid.start)

    def reject(program: BrainfuckBuilder) -> None:
        program.set_byte(workspace.all_valid.start, 0)
        program.move_to(workspace.invalid.start)

    builder.if_nonzero_once(workspace.invalid.start, reject)
    builder.move_to(records.end - 1)
    emit_shift_right(builder, records, TOKEN_RECORD_BYTES)
    builder.move_to(workspace.positions.start)
    builder.move_byte(workspace.positions.start, records.start)
    for offset in range(workspace.tokens.length):
        builder.move_to(workspace.tokens.start + offset)
        builder.move_byte(
            workspace.tokens.start + offset,
            records.start + 1 + offset,
        )
    emit_shift_left(builder, order, 2)
    operations.word_sub(
        list(range(workspace.remaining.start, workspace.remaining.end)),
        list(range(workspace.one.start, workspace.one.end)),
        list(range(workspace.following.start, workspace.following.end)),
    )
    operations.copy_word(
        list(range(workspace.following.start, workspace.following.end)),
        list(range(workspace.remaining.start, workspace.remaining.end)),
    )
    operations.word_nonzero(
        list(range(workspace.remaining.start, workspace.remaining.end)),
        workspace.run.start,
    )
    builder.move_to(workspace.run.start)
    builder.emit("]")
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("document preprocessing changed its anchor")
    return workspace.all_valid.start


def emit_pop_record(
    builder: BrainfuckBuilder,
    records: Region,
    positions: int,
    tokens: Region,
) -> None:
    """Pop the oldest preprocessed record into fixed model-input cells."""
    if records.length < TOKEN_RECORD_BYTES or records.length % TOKEN_RECORD_BYTES:
        raise ValueError("token-record queue geometry differs")
    if tokens.length != 9:
        raise ValueError("model token destination must contain nine bytes")
    anchor = builder.pointer
    source = records.end - TOKEN_RECORD_BYTES
    builder.move_to(source)
    builder.move_byte(source, positions)
    for offset in range(tokens.length):
        builder.move_to(source + 1 + offset)
        builder.move_byte(source + 1 + offset, tokens.start + offset)
    emit_shift_right(builder, records, TOKEN_RECORD_BYTES)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("token-record pop changed its generation anchor")
