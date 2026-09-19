#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Reusable whole-sequence forward operations for Phase 2 training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool, StridedScratchPool, Word
from layout import Region, TapeAllocator
from modelops import FP_ONE, SamplingWorkspace


@dataclass(frozen=True)
class WideMatrixWorkspace:
    """Sliding row workspace for one wide-Q16.48 matrix input width."""

    outer_controls: Region
    inner_controls: Region
    scratch: Region
    row_outputs: Region
    nin: int
    max_nout: int
    lane_count: int

    @property
    def row_stride(self) -> int:
        return 8 * self.nin

    @property
    def lane_length(self) -> int:
        return self.row_stride + 8


class TrainingForwardOperations:
    """Training-only architecture macros composed from the gated substrate."""

    def __init__(self, builder: BrainfuckBuilder, tape: TapeAllocator) -> None:
        self.builder = builder
        scratch = tape.by_name("arith_scratch")
        self.pool = LinearScratchPool(scratch.start, scratch.length)
        self.ops = BFOperations(builder, self.pool)
        try:
            self.row_copy_controls = tape.by_name("row_copy_controls")
            self.row_copy_temporary = tape.by_name("row_copy_temporary")
        except KeyError:
            self.row_copy_controls = None
            self.row_copy_temporary = None

    @staticmethod
    def _validate_words(words: Sequence[Word], count: int, label: str) -> None:
        if len(words) != count or any(len(word) != 8 for word in words):
            raise ValueError(f"{label} must contain {count} Q16.48 words")

    @staticmethod
    def _contiguous_words(words: Sequence[Word], label: str) -> tuple[int, int]:
        if not words or any(len(word) != 8 for word in words):
            raise ValueError(f"{label} must contain Q16.48 words")
        cells = [cell for word in words for cell in word]
        if cells != list(range(cells[0], cells[0] + len(cells))):
            raise ValueError(f"{label} must be contiguous")
        return cells[0], len(cells)

    def copy_bytes_traveling(
        self,
        source_start: int,
        destination_start: int,
        count: int,
    ) -> None:
        """Preserving sequential copy through one compact runtime BF loop."""
        controls = self.row_copy_controls
        temporary = self.row_copy_temporary
        if controls is None or temporary is None:
            raise ValueError("row-copy workspace is absent")
        if (
            count <= 0
            or controls.length < count + 1
            or temporary.length < count + 1
        ):
            raise ValueError("row-copy workspace is too short")
        anchor = self.builder.pointer
        pool = StridedScratchPool(temporary.start, temporary.length, 1)
        traveling = BFOperations(self.builder, pool)
        self.builder.move_to(controls.start)
        for _ in range(count):
            self.builder.emit("+>")
            self.builder.pointer += 1
        sentinel = controls.start + count
        self.builder.move_to(controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.copy_byte(source_start, destination_start)
        self.builder.move_to(controls.start + 1)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        self.builder.move_to(anchor)

    def select_byte(
        self,
        selector: int,
        source: Sequence[int],
        output: int,
    ) -> None:
        """Select one byte from a compile-time-sized runtime-indexed table."""
        if not 1 <= len(source) <= 255:
            raise ValueError("byte selection table must contain 1..255 cells")
        anchor = self.builder.pointer
        self.builder.set_byte(output, 0)
        with self.ops.scratch() as match_cell:
            match = match_cell[0]
            for index, cell in enumerate(source):
                self.ops.byte_equal_constant(selector, index, match)

                def copy_selected(
                    program: BrainfuckBuilder,
                    source_cell: int = cell,
                ) -> None:
                    self.ops.copy_byte(source_cell, output)

                self.builder.if_nonzero_once(match, copy_selected)
        self.builder.move_to(anchor)

    def select_word(
        self,
        selector: int,
        source: Sequence[Word],
        output: Word,
    ) -> None:
        """Select one Q16.48 word from a runtime-indexed table."""
        if not 1 <= len(source) <= 255 or len(output) != 8:
            raise ValueError("invalid Q16.48 selection table")
        anchor = self.builder.pointer
        source_start, _ = self._contiguous_words(source, "selection source")
        output_start, output_bytes = self._contiguous_words(
            [output], "selection output"
        )
        for cell in range(output_start, output_start + output_bytes):
            self.builder.move_to(cell)
            self.builder.clear_here()
        with self.ops.scratch() as match_cell:
            match = match_cell[0]
            for index in range(len(source)):
                self.ops.byte_equal_constant(selector, index, match)

                def copy_selected(
                    program: BrainfuckBuilder,
                    source_offset: int = index * 8,
                ) -> None:
                    self.copy_bytes_traveling(
                        source_start + source_offset,
                        output_start,
                        output_bytes,
                    )

                self.builder.if_nonzero_once(match, copy_selected)
        self.builder.move_to(anchor)

    def select_row(
        self,
        selector: int,
        source: Sequence[Word],
        rows: int,
        columns: int,
        output: Sequence[Word],
    ) -> None:
        """Select one row of a row-major wide-Q16.48 matrix at runtime."""
        if not 1 <= rows <= 255 or columns <= 0:
            raise ValueError("invalid row-selection dimensions")
        self._validate_words(source, rows * columns, "row-selection source")
        self._validate_words(output, columns, "row-selection output")
        anchor = self.builder.pointer
        source_start, _ = self._contiguous_words(
            source, "row-selection source"
        )
        output_start, row_bytes = self._contiguous_words(
            output, "row-selection output"
        )
        for cell in range(output_start, output_start + row_bytes):
            self.builder.move_to(cell)
            self.builder.clear_here()
        with self.ops.scratch() as match_cell:
            match = match_cell[0]
            for row in range(rows):
                self.ops.byte_equal_constant(selector, row, match)

                def copy_selected(
                    program: BrainfuckBuilder,
                    source_offset: int = row * row_bytes,
                ) -> None:
                    self.copy_bytes_traveling(
                        source_start + source_offset,
                        output_start,
                        row_bytes,
                    )

                self.builder.if_nonzero_once(match, copy_selected)
        self.builder.move_to(anchor)

    def store_row(
        self,
        selector: int,
        source: Sequence[Word],
        rows: int,
        destination: Sequence[Word],
    ) -> None:
        """Store one vector into a runtime-selected row without host indexing."""
        columns = len(source)
        if not 1 <= rows <= 255 or columns <= 0:
            raise ValueError("invalid row-store dimensions")
        self._validate_words(source, columns, "row-store source")
        self._validate_words(
            destination,
            rows * columns,
            "row-store destination",
        )
        anchor = self.builder.pointer
        source_start, row_bytes = self._contiguous_words(
            source, "row-store source"
        )
        destination_start, _ = self._contiguous_words(
            destination, "row-store destination"
        )
        with self.ops.scratch() as match_cell:
            match = match_cell[0]
            for row in range(rows):
                self.ops.byte_equal_constant(selector, row, match)

                def store_selected(
                    program: BrainfuckBuilder,
                    destination_offset: int = row * row_bytes,
                ) -> None:
                    self.copy_bytes_traveling(
                        source_start,
                        destination_start + destination_offset,
                        row_bytes,
                    )

                self.builder.if_nonzero_once(match, store_selected)
        self.builder.move_to(anchor)

    def wide_linear(
        self,
        source: Sequence[Word],
        weights: Sequence[Word],
        nout: int,
        nin: int,
        output: Sequence[Word],
        workspace: WideMatrixWorkspace,
    ) -> None:
        """Exact row-major wide-Q16.48 matrix-vector product."""
        self._validate_words(source, nin, "wide-linear input")
        self._validate_words(weights, nout * nin, "wide-linear weights")
        self._validate_words(output, nout, "wide-linear output")
        if nin != workspace.nin or nout > workspace.max_nout:
            raise ValueError("wide linear exceeds its workspace")
        row_stride = workspace.row_stride
        lane_length = workspace.lane_length
        required_controls = row_stride * nout + 1
        if (
            workspace.outer_controls.length < required_controls
            or workspace.inner_controls.length < required_controls
            or workspace.row_outputs.length < row_stride * nout + 8
        ):
            raise ValueError("wide-linear control/output workspace is too short")
        required_scratch = (
            workspace.lane_count * lane_length
            + row_stride * (workspace.max_nout + 1)
        )
        if workspace.scratch.length < required_scratch:
            raise ValueError("wide-linear scratch workspace is too short")

        anchor = self.builder.pointer
        pool = StridedScratchPool(
            workspace.scratch.start,
            lane_length,
            workspace.lane_count,
        )
        activation = pool.allocate(8)
        accumulator = pool.allocate(8)
        product = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)

        for column, word in enumerate(source):
            for byte, lane in zip(word, activation, strict=True):
                self.ops.copy_byte(byte, lane + 8 * column)

        self.builder.move_to(workspace.outer_controls.start)
        for _ in range(nout):
            self.builder.emit("+" + ">" * row_stride)
            self.builder.pointer += row_stride
        outer_sentinel = workspace.outer_controls.start + row_stride * nout
        self.builder.move_to(workspace.outer_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")

        traveling.clear_word(accumulator)
        self.builder.move_to(workspace.inner_controls.start)
        for _ in range(nin):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        inner_sentinel = workspace.inner_controls.start + row_stride
        self.builder.move_to(workspace.inner_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.fp_mul(activation, weights[0], product)
        traveling.word_add(accumulator, product, accumulator)
        for current in accumulator:
            self.builder.move_byte(current, current + 8)
        self.builder.move_to(workspace.inner_controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = inner_sentinel

        for byte_index, current in enumerate(accumulator):
            self.builder.move_byte(
                current + row_stride,
                workspace.row_outputs.start + byte_index,
            )
        for current in reversed(activation):
            for column in range(nin):
                self.builder.move_byte(
                    current + 8 * column,
                    current + row_stride + 8 * column,
                )
        self.builder.move_to(workspace.outer_controls.start + row_stride)
        self.builder.emit("]")
        self.builder.pointer = outer_sentinel

        final_shift = row_stride * nout
        for current in activation:
            for column in range(nin):
                self.builder.move_byte(
                    current + final_shift + 8 * column,
                    current + 8 * column,
                )
        for row, word in enumerate(output):
            for byte_index, byte in enumerate(word):
                self.builder.move_byte(
                    workspace.row_outputs.start
                    + row_stride * row
                    + byte_index,
                    byte,
                )
        self.builder.move_to(anchor)

    def softmax(
        self,
        logits: Sequence[Word],
        probabilities: Sequence[Word],
        workspace: SamplingWorkspace,
    ) -> None:
        """Canonical training softmax without inference temperature scaling."""
        count = len(logits)
        self._validate_words(logits, count, "softmax logits")
        self._validate_words(probabilities, count, "softmax probabilities")
        if count < 1 or workspace.controls.length < count * 8 + 8:
            raise ValueError("softmax controls are too short")
        if workspace.lanes.length != (
            workspace.lane_count * workspace.lane_length
        ):
            raise ValueError("invalid softmax lanes")

        anchor = self.builder.pointer
        pool = StridedScratchPool(
            workspace.lanes.start,
            workspace.lane_length,
            workspace.lane_count,
        )
        maximum = pool.allocate(8)
        maximum_lane = pool.allocate(8)
        less = pool.allocate(1)[0]
        difference = pool.allocate(8)
        exponential = pool.allocate(8)
        total_lane = pool.allocate(8)
        total = pool.allocate(8)
        zero = pool.allocate(8)
        one = pool.allocate(8)
        inverse = pool.allocate(8)
        inverse_lane = pool.allocate(8)
        total_is_zero = pool.allocate(1)[0]
        traveling = BFOperations(self.builder, pool)

        traveling.copy_word(logits[0], maximum)
        if count > 1:
            traveling.copy_word(
                maximum,
                [cell + 8 for cell in maximum_lane],
            )
            self.builder.move_to(workspace.controls.start + 8)
            for _ in range(count - 1):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            sentinel = workspace.controls.start + count * 8
            self.builder.move_to(workspace.controls.start + 8)
            self.builder.emit("[")
            self.builder.emit("-")
            traveling.signed_less(
                [cell + 8 for cell in maximum_lane],
                logits[1],
                less,
            )

            def replace_maximum(program: BrainfuckBuilder) -> None:
                traveling.copy_word(
                    logits[1],
                    [cell + 8 for cell in maximum_lane],
                )

            self.builder.if_nonzero_once(less, replace_maximum)
            for current in maximum_lane:
                self.builder.move_byte(current + 8, current + 16)
            self.builder.move_to(workspace.controls.start + 16)
            self.builder.emit("]")
            self.builder.pointer = sentinel
            for current, destination in zip(
                (cell + count * 8 for cell in maximum_lane),
                maximum,
                strict=True,
            ):
                self.builder.move_byte(current, destination)

        traveling.copy_word(maximum, maximum_lane)
        traveling.clear_word(total_lane)
        self.builder.move_to(workspace.controls.start)
        for _ in range(count):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        sentinel = workspace.controls.start + count * 8
        self.builder.move_to(workspace.controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.word_sub(logits[0], maximum_lane, difference)
        traveling.fp_safe_exp(difference, exponential)
        traveling.copy_word(exponential, probabilities[0])
        traveling.word_add(total_lane, exponential, total_lane)
        for current in maximum_lane:
            self.builder.move_byte(current, current + 8)
        for current in total_lane:
            self.builder.move_byte(current, current + 8)
        self.builder.move_to(workspace.controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        for current, destination in zip(
            (cell + count * 8 for cell in total_lane),
            total,
            strict=True,
        ):
            self.builder.move_byte(current, destination)
        traveling.clear_word(zero)
        traveling.word_equal(total, zero, total_is_zero)

        def force_nonzero_total(program: BrainfuckBuilder) -> None:
            traveling.set_word(total, 1)

        self.builder.if_nonzero_once(total_is_zero, force_nonzero_total)
        traveling.set_word(one, FP_ONE)
        traveling.fp_div(one, total, inverse)
        traveling.copy_word(inverse, inverse_lane)
        self.builder.move_to(workspace.controls.start)
        for _ in range(count):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        self.builder.move_to(workspace.controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.fp_mul(probabilities[0], inverse_lane, probabilities[0])
        for current in inverse_lane:
            self.builder.move_byte(current, current + 8)
        self.builder.move_to(workspace.controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        self.builder.move_to(anchor)

    def accumulate_cross_entropy(
        self,
        probabilities: Sequence[Word],
        target: int,
        total_loss: Word,
    ) -> None:
        """Add -safe_log(max(probabilities[target], 4 raw units))."""
        count = len(probabilities)
        self._validate_words(probabilities, count, "loss probabilities")
        if len(total_loss) != 8:
            raise ValueError("loss accumulator must be Q16.48")
        anchor = self.builder.pointer
        with self.ops.scratch(33) as cells:
            selected = cells[0:8]
            floor_value = cells[8:16]
            below_floor = cells[16]
            logarithm = cells[17:25]
            negative_logarithm = cells[25:33]
            self.select_word(target, probabilities, selected)
            self.ops.set_word(floor_value, 4)
            self.ops.signed_less(selected, floor_value, below_floor)

            def apply_floor(program: BrainfuckBuilder) -> None:
                self.ops.set_word(selected, 4)

            self.builder.if_nonzero_once(below_floor, apply_floor)
            self.ops.fp_safe_log(selected, logarithm)
            self.ops.word_negate(logarithm, negative_logarithm)
            self.ops.word_add(total_loss, negative_logarithm, total_loss)
        self.builder.move_to(anchor)

    def average_loss(
        self,
        total_loss: Word,
        sequence_length: int,
        output: Word,
    ) -> None:
        """Divide the accumulated loss by a runtime u8 sequence length."""
        if len(total_loss) != 8 or len(output) != 8:
            raise ValueError("average loss operands must be Q16.48")
        anchor = self.builder.pointer
        with self.ops.scratch(8) as denominator:
            self.ops.clear_word(denominator)
            self.ops.copy_byte(sequence_length, denominator[6])
            self.ops.fp_div(total_loss, denominator, output)
        self.builder.move_to(anchor)
