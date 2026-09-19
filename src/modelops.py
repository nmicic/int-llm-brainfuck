#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Phase 1 model-level Brainfuck macros built from gated integer primitives."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool, StridedScratchPool, Word
from layout import Region, TapeAllocator


FP_ONE = 1 << 48


@dataclass(frozen=True)
class MatrixWorkspace:
    """Sliding row workspace for one canonical matrix input width."""

    outer_controls: Region
    inner_controls: Region
    scratch: Region
    row_outputs: Region
    nin: int
    max_nout: int
    lane_count: int

    @property
    def row_stride(self) -> int:
        return 2 * self.nin

    @property
    def lane_length(self) -> int:
        return self.row_stride + 2


@dataclass(frozen=True)
class AttentionWorkspace:
    outer_controls: Region
    dot_controls: Region
    value_controls: Region
    scratch: Region
    trace: Region
    lane_count: int

    row_stride: int = 64
    lane_length: int = 72


@dataclass(frozen=True)
class DynamicAttentionWorkspace:
    head_controls: Region
    sequence_controls: Region
    inner_controls: Region
    active_flags: Region
    q_replica: Region
    scores: Region
    weights: Region
    scratch: Region
    lane_count: int

    head_stride: int = 64
    sequence_stride: int = 256
    lane_length: int = 264


@dataclass(frozen=True)
class SamplingWorkspace:
    controls: Region
    lanes: Region
    lane_count: int
    lane_length: int = 224


class ModelOperations:
    """Architecture macros with checked entry/exit pointer contracts."""

    def __init__(self, builder: BrainfuckBuilder, tape: TapeAllocator) -> None:
        self.builder = builder
        scratch = tape.by_name("arith_scratch")
        self.pool = LinearScratchPool(scratch.start, scratch.length)
        self.ops = BFOperations(builder, self.pool)
        self._matrix_inputs: dict[int, tuple[tuple[tuple[int, ...], ...], int]] = {}

    @staticmethod
    def words(start: int, count: int) -> list[list[int]]:
        return [list(range(start + index * 8, start + (index + 1) * 8)) for index in range(count)]

    def embedding_bos_position_zero(
        self,
        output: Sequence[Word],
        controls: Region,
        lanes: Region,
        lane_length: int,
        lane_count: int,
    ) -> None:
        """Compute WTE[BOS=26] + WPE[0] directly from packed codes."""
        if len(output) != 32 or any(len(word) != 8 for word in output):
            raise ValueError("embedding output must contain 32 Q16.48 words")
        if controls.length < 66 or lanes.length != lane_length * lane_count:
            raise ValueError("invalid embedding workspace")
        wte = 1_184 + 26 * 32 * 2
        wpe = 2_912
        self.embedding_from_packed_rows(
            wte,
            wpe,
            output,
            controls,
            lanes,
            lane_length,
            lane_count,
        )

    def embedding_from_packed_rows(
        self,
        token_row: int,
        position_row: int,
        output: Sequence[Word],
        controls: Region,
        lanes: Region,
        lane_length: int,
        lane_count: int,
    ) -> None:
        if len(output) != 32 or any(len(word) != 8 for word in output):
            raise ValueError("embedding output must contain 32 Q16.48 words")
        if controls.length < 66 or lanes.length != lane_length * lane_count:
            raise ValueError("invalid embedding workspace")
        anchor = self.builder.pointer
        self.builder.move_to(controls.start)
        for _ in range(32):
            self.builder.emit("+>>")
            self.builder.pointer += 2
        sentinel = controls.start + 64
        if self.builder.pointer != sentinel:
            raise AssertionError("embedding marker initialization drift")

        pool = StridedScratchPool(lanes.start, lane_length, lane_count)
        token_value = pool.allocate(8)
        position_value = pool.allocate(8)
        result_value = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)
        self.builder.move_to(controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.expand_f12([token_row, token_row + 1], token_value)
        traveling.expand_f12([position_row, position_row + 1], position_value)
        traveling.word_add(token_value, position_value, result_value)
        self.builder.move_to(controls.start + 2)
        self.builder.emit("]")
        self.builder.pointer = sentinel

        for index, word in enumerate(output):
            for byte, lane in zip(word, result_value, strict=True):
                self.builder.move_byte(lane + 2 * index, byte)
        self.builder.move_to(anchor)

    def copy_bytes_traveling(
        self,
        source_start: int,
        destination_start: int,
        count: int,
        controls: Region,
        temporary_lane: Region,
    ) -> None:
        """Preserving sequential byte copy with one runtime BF loop."""
        if count <= 0:
            raise ValueError("traveling byte copy must be nonempty")
        if controls.length < count + 1 or temporary_lane.length < count + 1:
            raise ValueError("traveling byte-copy workspace is too short")
        anchor = self.builder.pointer
        pool = StridedScratchPool(temporary_lane.start, temporary_lane.length, 1)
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

    def select_packed_row(
        self,
        selector: int,
        source_start: int,
        rows: int,
        row_bytes: int,
        destination_start: int,
        copy_controls: Region,
        copy_temporary: Region,
    ) -> None:
        """Runtime-select one packed row without decoding it on the host."""
        if not 1 <= rows <= 255 or row_bytes <= 0:
            raise ValueError("invalid packed row table")
        anchor = self.builder.pointer
        with self.ops.scratch() as match_cell:
            match = match_cell[0]
            for row in range(rows):
                self.ops.byte_equal_constant(selector, row, match)

                def copy_selected(
                    program: BrainfuckBuilder,
                    offset: int = source_start + row * row_bytes,
                ) -> None:
                    self.copy_bytes_traveling(
                        offset,
                        destination_start,
                        row_bytes,
                        copy_controls,
                        copy_temporary,
                    )

                self.builder.if_nonzero_once(match, copy_selected)
        self.builder.move_to(anchor)

    def rmsnorm(
        self,
        source: Sequence[Word],
        output: Sequence[Word],
        controls: Region,
        lanes: Region,
        lane_length: int,
        lane_count: int,
        *,
        scale_output: Word | None = None,
        mean_epsilon_output: Word | None = None,
    ) -> None:
        """Exact canonical RMSNorm, optionally retaining backward state."""
        if len(source) != 32 or len(output) != 32:
            raise ValueError("Phase 1 RMSNorm requires 32 elements")
        if any(len(word) != 8 for word in (*source, *output)):
            raise ValueError("RMSNorm values must be Q16.48 words")
        if scale_output is not None and len(scale_output) != 8:
            raise ValueError("RMSNorm scale output must be Q16.48")
        if mean_epsilon_output is not None and len(mean_epsilon_output) != 8:
            raise ValueError("RMSNorm mean-plus-epsilon output must be Q16.48")
        if controls.length < 264 or lanes.length != lane_length * lane_count:
            raise ValueError("invalid RMSNorm workspace")
        anchor = self.builder.pointer
        with self.ops.scratch(48) as cells:
            total = cells[0:8]
            product = cells[8:16]
            mean = cells[16:24]
            epsilon = cells[24:32]
            mean_epsilon = cells[32:40]
            scale = cells[40:48]
            pool = StridedScratchPool(lanes.start, lane_length, lane_count)
            lane_product = pool.allocate(8)
            accumulator = pool.allocate(8)
            continuation = pool.allocate(1)[0]
            scale_lane = pool.allocate(8)
            traveling = BFOperations(self.builder, pool)

            self.ops.clear_word([byte for byte in accumulator])
            self.builder.move_to(continuation)
            for _ in range(31):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            self.builder.move_to(controls.start)
            for _ in range(32):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            sentinel = controls.start + 256
            self.builder.move_to(controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            traveling.fp_mul(source[0], source[0], lane_product)
            traveling.word_add(accumulator, lane_product, accumulator)

            def carry_sum(program: BrainfuckBuilder) -> None:
                for current in accumulator:
                    program.move_byte(current, current + 8)

            self.builder.if_nonzero_once(continuation, carry_sum)
            self.builder.move_to(controls.start + 8)
            self.builder.emit("]")
            self.builder.pointer = sentinel
            for current, destination in zip(
                (cell + 31 * 8 for cell in accumulator), total, strict=True
            ):
                self.builder.move_byte(current, destination)

            self.ops.copy_word(total, mean)
            # Reachable RMS sums are nonnegative, so five arithmetic shifts
            # are exactly the C oracle's truncating integer division by 32.
            for _ in range(5):
                self.ops.shift_right_one(mean, mean, arithmetic=True)
            self.ops.set_word(epsilon, FP_ONE // 100_000)
            self.ops.word_add(mean, epsilon, mean_epsilon)
            self.ops.fp_inv_sqrt(mean_epsilon, scale)
            for source_byte, lane in zip(scale, scale_lane, strict=True):
                self.ops.copy_byte(source_byte, lane)

            self.builder.move_to(controls.start)
            for _ in range(32):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            self.builder.move_to(controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            traveling.fp_mul(source[0], scale_lane, output[0])
            for current in scale_lane:
                self.builder.move_byte(current, current + 8)
            self.builder.move_to(controls.start + 8)
            self.builder.emit("]")
            self.builder.pointer = sentinel
            if scale_output is not None:
                self.ops.copy_word(scale, scale_output)
            if mean_epsilon_output is not None:
                self.ops.copy_word(mean_epsilon, mean_epsilon_output)
        self.builder.move_to(anchor)

    def emit_raw_words(self, stage_id: int, words: Sequence[Word], output_cell: int) -> None:
        if not 0 <= stage_id <= 255 or len(words) >= 1 << 16:
            raise ValueError("invalid trace record dimensions")
        if any(len(word) != 8 for word in words):
            raise ValueError("trace records require 64-bit words")
        anchor = self.builder.pointer
        header = b"BFTR" + bytes((stage_id,)) + len(words).to_bytes(2, "little")
        self.builder.print_constant(header, output_cell)
        for word in words:
            for byte in word:
                self.builder.move_to(byte)
                self.builder.emit(".")
        self.builder.move_to(anchor)

    def copy_words(self, source: Sequence[Word], output: Sequence[Word]) -> None:
        if len(source) != len(output):
            raise ValueError("vector copy length mismatch")
        anchor = self.builder.pointer
        for left, right in zip(source, output, strict=True):
            self.ops.copy_word(left, right)
        self.builder.move_to(anchor)

    def store_kv_at_position(
        self,
        position: int,
        key: Sequence[Word],
        value: Sequence[Word],
        key_cache: Sequence[Word],
        value_cache: Sequence[Word],
    ) -> None:
        """Store one runtime-selected 32-word K/V record in the 8-slot cache."""
        if any(len(vector) != 32 for vector in (key, value)):
            raise ValueError("K/V records must contain 32 words")
        if any(len(vector) != 256 for vector in (key_cache, value_cache)):
            raise ValueError("K/V caches must contain eight 32-word records")
        if any(
            len(word) != 8
            for vector in (key, value, key_cache, value_cache)
            for word in vector
        ):
            raise ValueError("K/V cache values must be Q16.48 words")

        anchor = self.builder.pointer
        with self.ops.scratch() as match_cell:
            match = match_cell[0]
            for slot in range(8):
                self.ops.byte_equal_constant(position, slot, match)

                def store_selected(
                    program: BrainfuckBuilder,
                    start: int = slot * 32,
                ) -> None:
                    self.copy_words(key, key_cache[start : start + 32])
                    self.copy_words(value, value_cache[start : start + 32])

                self.builder.if_nonzero_once(match, store_selected)
        self.builder.move_to(anchor)

    def vector_add32(
        self,
        left: Sequence[Word],
        right: Sequence[Word],
        output: Sequence[Word],
        controls: Region,
        lanes: Region,
        lane_length: int,
        lane_count: int,
    ) -> None:
        if any(len(vector) != 32 for vector in (left, right, output)):
            raise ValueError("vector_add32 requires three 32-element vectors")
        if controls.length < 264 or lanes.length != lane_length * lane_count:
            raise ValueError("invalid vector-add workspace")
        anchor = self.builder.pointer
        pool = StridedScratchPool(lanes.start, lane_length, lane_count)
        traveling = BFOperations(self.builder, pool)
        self.builder.move_to(controls.start)
        for _ in range(32):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        sentinel = controls.start + 256
        self.builder.move_to(controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.word_add(left[0], right[0], output[0])
        self.builder.move_to(controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        self.builder.move_to(anchor)

    def relu_in_place(
        self,
        values: Sequence[Word],
        controls: Region,
        lanes: Region,
        lane_length: int,
        lane_count: int,
    ) -> None:
        count = len(values)
        if count <= 0 or any(len(word) != 8 for word in values):
            raise ValueError("ReLU requires nonempty Q16.48 input")
        if controls.length < count * 8 + 8:
            raise ValueError("ReLU controls are too short")
        if lanes.length != lane_length * lane_count:
            raise ValueError("invalid ReLU scratch workspace")
        anchor = self.builder.pointer
        pool = StridedScratchPool(lanes.start, lane_length, lane_count)
        zero = pool.allocate(8)
        positive = pool.allocate(1)[0]
        nonpositive = pool.allocate(1)[0]
        traveling = BFOperations(self.builder, pool)
        self.builder.move_to(controls.start)
        for _ in range(count):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        sentinel = controls.start + count * 8
        self.builder.move_to(controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.clear_word(zero)
        traveling.signed_less(zero, values[0], positive)
        traveling.is_zero(positive, nonpositive)

        def clear_value(program: BrainfuckBuilder) -> None:
            traveling.clear_word(values[0])

        self.builder.if_nonzero_once(nonpositive, clear_value)
        self.builder.move_to(controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        self.builder.move_to(anchor)

    def packed_linear(
        self,
        source: Sequence[Word],
        weight_offset: int,
        nout: int,
        nin: int,
        output: Sequence[Word],
        workspace: MatrixWorkspace,
        *,
        reuse_input: bool = False,
    ) -> None:
        """Exact row-major packed F12 matrix-vector product."""
        if len(source) != nin or len(output) != nout:
            raise ValueError("packed linear dimensions do not match vectors")
        if any(len(word) != 8 for word in (*source, *output)):
            raise ValueError("packed linear values must be Q16.48 words")
        if nin != workspace.nin or nout > workspace.max_nout:
            raise ValueError("packed linear exceeds its row workspace")
        row_stride = workspace.row_stride
        lane_length = workspace.lane_length
        required_controls = row_stride * nout + 1
        if (
            workspace.outer_controls.length < required_controls
            or workspace.inner_controls.length < required_controls
            or workspace.row_outputs.length < row_stride * nout + 8
        ):
            raise ValueError("packed linear control/output workspace is too short")
        required_scratch = (
            workspace.lane_count * lane_length
            + row_stride * (workspace.max_nout + 1)
        )
        if workspace.scratch.length < required_scratch:
            raise ValueError("packed linear scratch workspace is too short")
        anchor = self.builder.pointer
        pool = StridedScratchPool(
            workspace.scratch.start, lane_length, workspace.lane_count
        )
        activation = pool.allocate(8)
        accumulator = pool.allocate(8)
        product = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)

        input_key = (tuple(tuple(word) for word in source), nin)
        previous_key = self._matrix_inputs.get(workspace.scratch.start)
        if reuse_input:
            if previous_key != input_key:
                raise ValueError("packed linear input reuse does not match prior input")
        else:
            for column, word in enumerate(source):
                for byte, lane in zip(word, activation, strict=True):
                    self.ops.copy_byte(byte, lane + 2 * column)
            self._matrix_inputs[workspace.scratch.start] = input_key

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
            self.builder.emit("+>>")
            self.builder.pointer += 2
        inner_sentinel = workspace.inner_controls.start + row_stride
        self.builder.move_to(workspace.inner_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.packed_mul(
            activation, [weight_offset, weight_offset + 1], product
        )
        traveling.word_add(accumulator, product, accumulator)
        for current in accumulator:
            self.builder.move_byte(current, current + 2)
        self.builder.move_to(workspace.inner_controls.start + 2)
        self.builder.emit("]")
        self.builder.pointer = inner_sentinel

        for byte_index, current in enumerate(accumulator):
            self.builder.move_byte(
                current + row_stride, workspace.row_outputs.start + byte_index
            )
        # The next outer iteration shifts every static address by one packed
        # row.  Move the activation block by that same amount.  Descending
        # byte lanes prevent the intentionally overlapping sliding windows
        # from clobbering a not-yet-moved source lane.
        for current in reversed(activation):
            for column in range(nin):
                self.builder.move_byte(
                    current + 2 * column,
                    current + row_stride + 2 * column,
                )
        self.builder.move_to(workspace.outer_controls.start + row_stride)
        self.builder.emit("]")
        self.builder.pointer = outer_sentinel

        # Restore the common input block to row zero, making explicit reuse
        # by consecutive Q/K/V calls safe.
        final_shift = row_stride * nout
        for current in activation:
            for column in range(nin):
                self.builder.move_byte(
                    current + final_shift + 2 * column,
                    current + 2 * column,
                )
        for row, word in enumerate(output):
            for byte_index, byte in enumerate(word):
                self.builder.move_byte(
                    workspace.row_outputs.start + row_stride * row + byte_index,
                    byte,
                )
        self.builder.move_to(anchor)

    def packed_linear_sequence(
        self,
        source: Sequence[Word],
        jobs: Sequence[tuple[int, Sequence[Word]]],
        nout: int,
        nin: int,
        workspace: MatrixWorkspace,
        weight_buffer: Region,
        copy_controls: Region,
        copy_temporary: Region,
        job_control: int,
        job_phase: int,
    ) -> None:
        """Run same-shaped matrix jobs through one BF-resident kernel."""
        if not jobs or len(jobs) > 255:
            raise ValueError("invalid packed matrix job count")
        if len(source) != nin or any(len(output) != nout for _, output in jobs):
            raise ValueError("packed matrix sequence dimensions do not match")
        if nin != workspace.nin or nout > workspace.max_nout:
            raise ValueError("packed matrix sequence exceeds workspace")
        packed_bytes = 2 * nout * nin
        if weight_buffer.length < packed_bytes:
            raise ValueError("packed matrix weight buffer is too short")
        if copy_controls.length < packed_bytes + 1:
            raise ValueError("packed matrix copy controls are too short")
        if copy_temporary.length < packed_bytes + 1:
            raise ValueError("packed matrix copy temporary lane is too short")

        anchor = self.builder.pointer
        row_stride = workspace.row_stride
        lane_length = workspace.lane_length
        pool = StridedScratchPool(
            workspace.scratch.start, lane_length, workspace.lane_count
        )
        activation = pool.allocate(8)
        accumulator = pool.allocate(8)
        product = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)

        for column, word in enumerate(source):
            for byte, lane in zip(word, activation, strict=True):
                self.ops.copy_byte(byte, lane + 2 * column)

        def load_codes(raw_offset: int) -> None:
            load_anchor = self.builder.pointer
            copy_pool = StridedScratchPool(
                copy_temporary.start, copy_temporary.length, 1
            )
            copy_ops = BFOperations(self.builder, copy_pool)
            self.builder.move_to(copy_controls.start)
            for _ in range(packed_bytes):
                self.builder.emit("+>")
                self.builder.pointer += 1
            sentinel = copy_controls.start + packed_bytes
            self.builder.move_to(copy_controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            copy_ops.copy_byte(raw_offset, weight_buffer.start)
            self.builder.move_to(copy_controls.start + 1)
            self.builder.emit("]")
            self.builder.pointer = sentinel
            self.builder.move_to(load_anchor)

        def emit_kernel() -> None:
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
                self.builder.emit("+>>")
                self.builder.pointer += 2
            inner_sentinel = workspace.inner_controls.start + row_stride
            self.builder.move_to(workspace.inner_controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            traveling.packed_mul(
                activation, [weight_buffer.start, weight_buffer.start + 1], product
            )
            traveling.word_add(accumulator, product, accumulator)
            for current in accumulator:
                self.builder.move_byte(current, current + 2)
            self.builder.move_to(workspace.inner_controls.start + 2)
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
                        current + 2 * column,
                        current + row_stride + 2 * column,
                    )
            self.builder.move_to(workspace.outer_controls.start + row_stride)
            self.builder.emit("]")
            self.builder.pointer = outer_sentinel
            final_shift = row_stride * nout
            for current in activation:
                for column in range(nin):
                    self.builder.move_byte(
                        current + final_shift + 2 * column,
                        current + 2 * column,
                    )

        def move_output(destination: Sequence[Word]) -> None:
            for row, word in enumerate(destination):
                for byte_index, byte in enumerate(word):
                    self.builder.move_byte(
                        workspace.row_outputs.start
                        + row_stride * row
                        + byte_index,
                        byte,
                    )

        load_codes(jobs[0][0])
        self.builder.set_byte(job_control, len(jobs))
        self.builder.set_byte(job_phase, 0)
        with self.ops.scratch() as match_cell:
            match = match_cell[0]
            self.builder.move_to(job_control)
            self.builder.emit("[")
            self.builder.emit("-")
            emit_kernel()
            for index, (raw_offset, destination) in enumerate(jobs):
                self.ops.byte_equal_constant(job_phase, index, match)

                def finish_job(
                    program: BrainfuckBuilder,
                    target: Sequence[Word] = destination,
                    next_index: int = index + 1,
                ) -> None:
                    move_output(target)
                    if next_index < len(jobs):
                        load_codes(jobs[next_index][0])

                self.builder.if_nonzero_once(match, finish_job)
            self.builder.move_to(job_phase)
            self.builder.emit("+")
            self.builder.move_to(job_control)
            self.builder.emit("]")
        self.builder.move_to(anchor)

    def attention_position_zero(
        self,
        q: Sequence[Word],
        k: Sequence[Word],
        v: Sequence[Word],
        key_cache: Sequence[Word],
        value_cache: Sequence[Word],
        output: Sequence[Word],
        workspace: AttentionWorkspace,
    ) -> list[list[int]]:
        """Canonical four-head causal attention for BOS at position zero."""
        vectors = (q, k, v, key_cache, value_cache, output)
        if any(len(vector) != 32 for vector in vectors):
            raise ValueError("position-zero attention requires 32-element vectors")
        if any(len(word) != 8 for vector in vectors for word in vector):
            raise ValueError("attention values must be Q16.48 words")
        required_controls = workspace.row_stride * 4 + 1
        if any(
            region.length < required_controls
            for region in (
                workspace.outer_controls,
                workspace.dot_controls,
                workspace.value_controls,
            )
        ):
            raise ValueError("attention control workspace is too short")
        required_scratch = (
            workspace.lane_count * workspace.lane_length
            + workspace.row_stride * 5
        )
        if workspace.scratch.length < required_scratch or workspace.trace.length < 256:
            raise ValueError("attention data workspace is too short")

        anchor = self.builder.pointer
        self.copy_words(k, key_cache)
        self.copy_words(v, value_cache)
        pool = StridedScratchPool(
            workspace.scratch.start,
            workspace.lane_length,
            workspace.lane_count,
        )
        dot_product = pool.allocate(8)
        dot_accumulator = pool.allocate(8)
        dot = pool.allocate(8)
        scale = pool.allocate(8)
        attention_logit = pool.allocate(8)
        maximum = pool.allocate(8)
        difference = pool.allocate(8)
        exponential = pool.allocate(8)
        total = pool.allocate(8)
        one = pool.allocate(8)
        inverse = pool.allocate(8)
        weight = pool.allocate(8)
        weight_lane = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)

        self.builder.move_to(workspace.outer_controls.start)
        for _ in range(4):
            self.builder.emit("+" + ">" * workspace.row_stride)
            self.builder.pointer += workspace.row_stride
        outer_sentinel = workspace.outer_controls.start + 4 * workspace.row_stride
        self.builder.move_to(workspace.outer_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")

        traveling.clear_word(dot_accumulator)
        self.builder.move_to(workspace.dot_controls.start)
        for _ in range(8):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        dot_sentinel = workspace.dot_controls.start + workspace.row_stride
        self.builder.move_to(workspace.dot_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.fp_mul(q[0], key_cache[0], dot_product)
        traveling.word_add(dot_accumulator, dot_product, dot_accumulator)
        for current in dot_accumulator:
            self.builder.move_byte(current, current + 8)
        self.builder.move_to(workspace.dot_controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = dot_sentinel
        for current, destination in zip(
            (cell + workspace.row_stride for cell in dot_accumulator),
            dot,
            strict=True,
        ):
            self.builder.move_byte(current, destination)

        trace_words = [
            list(range(workspace.trace.start + field * 8, workspace.trace.start + (field + 1) * 8))
            for field in range(7)
        ]
        traveling.copy_word(dot, trace_words[0])
        traveling.set_word(scale, 99_516_432_383_215)
        traveling.fp_mul(dot, scale, attention_logit)
        traveling.copy_word(attention_logit, trace_words[1])
        traveling.copy_word(attention_logit, maximum)
        traveling.copy_word(maximum, trace_words[2])
        traveling.word_sub(attention_logit, maximum, difference)
        traveling.fp_safe_exp(difference, exponential)
        traveling.copy_word(exponential, trace_words[3])
        traveling.copy_word(exponential, total)
        traveling.copy_word(total, trace_words[4])
        traveling.set_word(one, FP_ONE)
        traveling.fp_div(one, total, inverse)
        traveling.copy_word(inverse, trace_words[5])
        traveling.fp_mul(exponential, inverse, weight)
        traveling.copy_word(weight, trace_words[6])

        traveling.copy_word(weight, weight_lane)
        self.builder.move_to(workspace.value_controls.start)
        for _ in range(8):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        value_sentinel = workspace.value_controls.start + workspace.row_stride
        self.builder.move_to(workspace.value_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.fp_mul(weight_lane, value_cache[0], output[0])
        for current in weight_lane:
            self.builder.move_byte(current, current + 8)
        self.builder.move_to(workspace.value_controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = value_sentinel

        self.builder.move_to(workspace.outer_controls.start + workspace.row_stride)
        self.builder.emit("]")
        self.builder.pointer = outer_sentinel
        self.builder.move_to(anchor)

        return [
            list(
                range(
                    workspace.trace.start + head * workspace.row_stride + field * 8,
                    workspace.trace.start + head * workspace.row_stride + (field + 1) * 8,
                )
            )
            for head in range(4)
            for field in range(7)
        ]

    def attention_dynamic(
        self,
        position: int,
        q: Sequence[Word],
        key_cache: Sequence[Word],
        value_cache: Sequence[Word],
        output: Sequence[Word],
        workspace: DynamicAttentionWorkspace,
    ) -> None:
        """Causal attention for runtime positions zero through seven."""
        if any(len(vector) != 32 for vector in (q, output)):
            raise ValueError("dynamic attention requires 32-element head vectors")
        if len(key_cache) != 256 or len(value_cache) != 256:
            raise ValueError("dynamic attention requires complete 8x32 caches")
        if any(
            len(word) != 8
            for vector in (q, key_cache, value_cache, output)
            for word in vector
        ):
            raise ValueError("dynamic attention values must be Q16.48 words")
        combined_span = 8 * workspace.sequence_stride + workspace.head_stride
        for region in (
            workspace.sequence_controls,
            workspace.inner_controls,
            workspace.active_flags,
            workspace.scores,
            workspace.weights,
        ):
            if region.length < combined_span:
                raise ValueError("dynamic attention sequence workspace is too short")
        if workspace.head_controls.length < 4 * workspace.head_stride + 1:
            raise ValueError("dynamic attention head controls are too short")
        if workspace.q_replica.length < combined_span + workspace.sequence_stride:
            raise ValueError("dynamic attention Q replica is too short")
        if workspace.scratch.length < (
            workspace.lane_count * workspace.lane_length
            + combined_span
            + workspace.sequence_stride
        ):
            raise ValueError("dynamic attention scratch is too short")

        anchor = self.builder.pointer
        pool = StridedScratchPool(
            workspace.scratch.start,
            workspace.lane_length,
            workspace.lane_count,
        )
        position_lane = pool.allocate(1)[0]
        constant = pool.allocate(1)[0]
        less = pool.allocate(1)[0]
        active = pool.allocate(1)[0]
        dot_product = pool.allocate(8)
        dot_accumulator = pool.allocate(8)
        dot = pool.allocate(8)
        scale = pool.allocate(8)
        maximum = pool.allocate(8)
        maximum_lane = pool.allocate(8)
        difference = pool.allocate(8)
        exponential = pool.allocate(8)
        total_lane = pool.allocate(8)
        total = pool.allocate(8)
        zero = pool.allocate(8)
        one = pool.allocate(8)
        inverse = pool.allocate(8)
        inverse_lane = pool.allocate(8)
        weight_lane = pool.allocate(8)
        value_product = pool.allocate(8)
        value_accumulator = pool.allocate(8)
        total_is_zero = pool.allocate(1)[0]
        traveling = BFOperations(self.builder, pool)

        score_word = list(range(workspace.scores.start, workspace.scores.start + 8))
        weight_word = list(range(workspace.weights.start, workspace.weights.start + 8))

        def initialize_active_flags(start: int = 0) -> None:
            for source_index in range(start, 8):
                traveling.set_byte(constant, source_index)
                traveling.unsigned_less([position_lane], [constant], less)
                traveling.is_zero(less, active)
                self.builder.move_byte(
                    active,
                    workspace.active_flags.start
                    + source_index * workspace.sequence_stride,
                )

        def initialize_sequence_controls(start: int = 0) -> int:
            control_start = (
                workspace.sequence_controls.start
                + start * workspace.sequence_stride
            )
            self.builder.move_to(control_start)
            for _ in range(start, 8):
                self.builder.emit("+" + ">" * workspace.sequence_stride)
                self.builder.pointer += workspace.sequence_stride
            return workspace.sequence_controls.start + 8 * workspace.sequence_stride

        self.ops.copy_byte(position, position_lane)
        self.builder.move_to(workspace.head_controls.start)
        for _ in range(4):
            self.builder.emit("+" + ">" * workspace.head_stride)
            self.builder.pointer += workspace.head_stride
        head_sentinel = workspace.head_controls.start + 4 * workspace.head_stride
        self.builder.move_to(workspace.head_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")

        # The inner dot-product loop advances by one Q16.48 word.  Replicate
        # the complete eight-word head so all eight iterations see their Q
        # element; the outer head loop translates this block by head_stride.
        for head_element in range(8):
            replica_start = workspace.q_replica.start + head_element * 8
            traveling.copy_word(
                q[head_element],
                list(range(replica_start, replica_start + 8)),
            )
        traveling.set_word(scale, 99_516_432_383_215)
        initialize_active_flags()
        sequence_sentinel = initialize_sequence_controls()
        self.builder.move_to(workspace.sequence_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")

        def score_active_source(program: BrainfuckBuilder) -> None:
            body_anchor = program.pointer
            traveling.clear_word(dot_accumulator)
            self.builder.move_to(workspace.inner_controls.start)
            for _ in range(8):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            inner_sentinel = workspace.inner_controls.start + workspace.head_stride
            self.builder.move_to(workspace.inner_controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            traveling.fp_mul(
                list(range(workspace.q_replica.start, workspace.q_replica.start + 8)),
                key_cache[0],
                dot_product,
            )
            traveling.word_add(dot_accumulator, dot_product, dot_accumulator)
            for current in dot_accumulator:
                self.builder.move_byte(current, current + 8)
            self.builder.move_to(workspace.inner_controls.start + 8)
            self.builder.emit("]")
            self.builder.pointer = inner_sentinel
            for current, destination in zip(
                (cell + workspace.head_stride for cell in dot_accumulator),
                dot,
                strict=True,
            ):
                self.builder.move_byte(current, destination)
            traveling.fp_mul(dot, scale, score_word)
            self.builder.move_to(body_anchor)

        self.builder.if_nonzero_once(
            workspace.active_flags.start, score_active_source
        )
        for byte in range(workspace.head_stride):
            self.builder.move_byte(
                workspace.q_replica.start + byte,
                workspace.q_replica.start + workspace.sequence_stride + byte,
            )
        for current in scale:
            self.builder.move_byte(
                current, current + workspace.sequence_stride
            )
        self.builder.move_to(
            workspace.sequence_controls.start + workspace.sequence_stride
        )
        self.builder.emit("]")
        self.builder.pointer = sequence_sentinel

        traveling.copy_word(score_word, maximum)
        traveling.copy_word(
            maximum,
            [cell + workspace.sequence_stride for cell in maximum_lane],
        )
        initialize_active_flags(1)
        maximum_sentinel = initialize_sequence_controls(1)
        self.builder.move_to(
            workspace.sequence_controls.start + workspace.sequence_stride
        )
        self.builder.emit("[")
        self.builder.emit("-")

        def consider_maximum(program: BrainfuckBuilder) -> None:
            body_anchor = program.pointer
            traveling.signed_less(
                [cell + workspace.sequence_stride for cell in maximum_lane],
                [cell + workspace.sequence_stride for cell in score_word],
                active,
            )

            def replace_maximum(inner: BrainfuckBuilder) -> None:
                traveling.copy_word(
                    [cell + workspace.sequence_stride for cell in score_word],
                    [cell + workspace.sequence_stride for cell in maximum_lane],
                )

            self.builder.if_nonzero_once(active, replace_maximum)
            self.builder.move_to(body_anchor)

        self.builder.if_nonzero_once(
            workspace.active_flags.start + workspace.sequence_stride,
            consider_maximum,
        )
        for current in maximum_lane:
            self.builder.move_byte(
                current + workspace.sequence_stride,
                current + 2 * workspace.sequence_stride,
            )
        self.builder.move_to(
            workspace.sequence_controls.start + 2 * workspace.sequence_stride
        )
        self.builder.emit("]")
        self.builder.pointer = maximum_sentinel
        for current, destination in zip(
            (cell + 8 * workspace.sequence_stride for cell in maximum_lane),
            maximum,
            strict=True,
        ):
            self.builder.move_byte(current, destination)

        initialize_active_flags()
        exponential_sentinel = initialize_sequence_controls()
        traveling.copy_word(maximum, maximum_lane)
        traveling.clear_word(total_lane)
        self.builder.move_to(workspace.sequence_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.clear_word(weight_word)

        def exponentiate_active_source(program: BrainfuckBuilder) -> None:
            body_anchor = program.pointer
            traveling.word_sub(score_word, maximum_lane, difference)
            traveling.fp_safe_exp(difference, exponential)
            traveling.copy_word(exponential, weight_word)
            traveling.word_add(total_lane, exponential, total_lane)
            self.builder.move_to(body_anchor)

        self.builder.if_nonzero_once(
            workspace.active_flags.start, exponentiate_active_source
        )
        for current in maximum_lane:
            self.builder.move_byte(current, current + workspace.sequence_stride)
        for current in total_lane:
            self.builder.move_byte(current, current + workspace.sequence_stride)
        self.builder.move_to(
            workspace.sequence_controls.start + workspace.sequence_stride
        )
        self.builder.emit("]")
        self.builder.pointer = exponential_sentinel
        for current, destination in zip(
            (cell + 8 * workspace.sequence_stride for cell in total_lane),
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

        initialize_active_flags()
        normalize_sentinel = initialize_sequence_controls()
        traveling.copy_word(inverse, inverse_lane)
        self.builder.move_to(workspace.sequence_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")

        def normalize_active_source(program: BrainfuckBuilder) -> None:
            body_anchor = program.pointer
            traveling.fp_mul(weight_word, inverse_lane, weight_word)
            self.builder.move_to(body_anchor)

        self.builder.if_nonzero_once(
            workspace.active_flags.start, normalize_active_source
        )
        for current in inverse_lane:
            self.builder.move_byte(current, current + workspace.sequence_stride)
        self.builder.move_to(
            workspace.sequence_controls.start + workspace.sequence_stride
        )
        self.builder.emit("]")
        self.builder.pointer = normalize_sentinel

        for head_element in range(8):
            traveling.clear_word(
                [cell + head_element * 8 for cell in value_accumulator]
            )
        initialize_active_flags()
        value_sentinel = initialize_sequence_controls()
        self.builder.move_to(workspace.sequence_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")

        def accumulate_active_value(program: BrainfuckBuilder) -> None:
            body_anchor = program.pointer
            traveling.copy_word(weight_word, weight_lane)
            self.builder.move_to(workspace.inner_controls.start)
            for _ in range(8):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            inner_sentinel = workspace.inner_controls.start + workspace.head_stride
            self.builder.move_to(workspace.inner_controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            traveling.fp_mul(weight_lane, value_cache[0], value_product)
            traveling.word_add(
                value_accumulator, value_product, value_accumulator
            )
            for current in weight_lane:
                self.builder.move_byte(current, current + 8)
            self.builder.move_to(workspace.inner_controls.start + 8)
            self.builder.emit("]")
            self.builder.pointer = inner_sentinel
            self.builder.move_to(body_anchor)

        self.builder.if_nonzero_once(
            workspace.active_flags.start, accumulate_active_value
        )
        for byte_lane in reversed(value_accumulator):
            for head_element in range(8):
                self.builder.move_byte(
                    byte_lane + head_element * 8,
                    byte_lane
                    + workspace.sequence_stride
                    + head_element * 8,
                )
        self.builder.move_to(
            workspace.sequence_controls.start + workspace.sequence_stride
        )
        self.builder.emit("]")
        self.builder.pointer = value_sentinel
        for head_element in range(8):
            for byte_lane, destination in zip(
                value_accumulator, output[head_element], strict=True
            ):
                self.builder.move_byte(
                    byte_lane
                    + 8 * workspace.sequence_stride
                    + head_element * 8,
                    destination,
                )

        self.builder.move_byte(position_lane, position_lane + workspace.head_stride)
        self.builder.move_to(
            workspace.head_controls.start + workspace.head_stride
        )
        self.builder.emit("]")
        self.builder.pointer = head_sentinel
        self.builder.move_to(anchor)

    def observe_words_fnv(
        self,
        words: Sequence[Word],
        hash_word: Word,
        workspace: SamplingWorkspace,
    ) -> None:
        byte_count = len(words) * 8
        if any(len(word) != 8 for word in words) or len(hash_word) != 8:
            raise ValueError("FNV observer requires 64-bit words")
        if workspace.controls.length < byte_count + 1:
            raise ValueError("FNV observer controls are too short")
        if workspace.lanes.length != workspace.lane_count * workspace.lane_length:
            raise ValueError("invalid FNV observer lanes")
        anchor = self.builder.pointer
        pool = StridedScratchPool(
            workspace.lanes.start, workspace.lane_length, workspace.lane_count
        )
        hash_lane = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)
        traveling.copy_word(hash_word, hash_lane)
        self.builder.move_to(workspace.controls.start)
        for _ in range(byte_count):
            self.builder.emit("+>")
            self.builder.pointer += 1
        sentinel = workspace.controls.start + byte_count
        self.builder.move_to(workspace.controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.fnv1a_step(hash_lane, words[0][0])
        for current in hash_lane:
            self.builder.move_byte(current, current + 1)
        self.builder.move_to(workspace.controls.start + 1)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        for current, destination in zip(
            (cell + byte_count for cell in hash_lane), hash_word, strict=True
        ):
            self.builder.move_byte(current, destination)
        self.builder.move_to(anchor)

    def temperature_and_softmax27(
        self,
        logits: Sequence[Word],
        probabilities: Sequence[Word],
        workspace: SamplingWorkspace,
    ) -> None:
        if len(logits) != 27 or len(probabilities) != 27:
            raise ValueError("sampling softmax requires 27 values")
        if workspace.controls.length < 224:
            raise ValueError("sampling controls are too short")
        anchor = self.builder.pointer
        pool = StridedScratchPool(
            workspace.lanes.start, workspace.lane_length, workspace.lane_count
        )
        inverse_temperature_lane = pool.allocate(8)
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

        with self.ops.scratch(24) as fixed:
            fixed_one = fixed[:8]
            temperature = fixed[8:16]
            inverse_temperature = fixed[16:24]
            self.ops.set_word(fixed_one, FP_ONE)
            self.ops.set_word(temperature, FP_ONE // 2)
            self.ops.fp_div(fixed_one, temperature, inverse_temperature)
            self.ops.copy_word(inverse_temperature, inverse_temperature_lane)

        self.builder.move_to(workspace.controls.start)
        for _ in range(27):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        sentinel = workspace.controls.start + 27 * 8
        self.builder.move_to(workspace.controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.fp_mul(logits[0], inverse_temperature_lane, logits[0])
        for current in inverse_temperature_lane:
            self.builder.move_byte(current, current + 8)
        self.builder.move_to(workspace.controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel

        traveling.copy_word(logits[0], maximum)
        traveling.copy_word(maximum, [cell + 8 for cell in maximum_lane])
        self.builder.move_to(workspace.controls.start + 8)
        for _ in range(26):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        self.builder.move_to(workspace.controls.start + 8)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.signed_less(
            [cell + 8 for cell in maximum_lane], logits[1], less
        )

        def replace_maximum(program: BrainfuckBuilder) -> None:
            traveling.copy_word(logits[1], [cell + 8 for cell in maximum_lane])

        self.builder.if_nonzero_once(less, replace_maximum)
        for current in maximum_lane:
            self.builder.move_byte(current + 8, current + 16)
        self.builder.move_to(workspace.controls.start + 16)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        for current, destination in zip(
            (cell + 27 * 8 for cell in maximum_lane), maximum, strict=True
        ):
            self.builder.move_byte(current, destination)

        traveling.copy_word(maximum, maximum_lane)
        traveling.clear_word(total_lane)
        self.builder.move_to(workspace.controls.start)
        for _ in range(27):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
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
            (cell + 27 * 8 for cell in total_lane), total, strict=True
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
        for _ in range(27):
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

    def weighted_choice27(
        self,
        probabilities: Sequence[Word],
        rng_state: Word,
        token_id: int,
        workspace: SamplingWorkspace,
    ) -> None:
        if len(probabilities) != 27 or len(rng_state) != 8:
            raise ValueError("weighted choice requires 27 weights and uint64 RNG")
        anchor = self.builder.pointer
        pool = StridedScratchPool(
            workspace.lanes.start, workspace.lane_length, workspace.lane_count
        )
        total_lane = pool.allocate(8)
        total = pool.allocate(8)
        uniform = pool.allocate(8)
        random_value = pool.allocate(8)
        random_lane = pool.allocate(8)
        cumulative = pool.allocate(8)
        index_lane = pool.allocate(1)[0]
        chosen_lane = pool.allocate(1)[0]
        selected_lane = pool.allocate(1)[0]
        less = pool.allocate(1)[0]
        unchosen = pool.allocate(1)[0]
        total_nonzero = pool.allocate(1)[0]
        traveling = BFOperations(self.builder, pool)

        traveling.clear_word(total_lane)
        self.builder.move_to(workspace.controls.start)
        for _ in range(27):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        sentinel = workspace.controls.start + 27 * 8
        self.builder.move_to(workspace.controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.word_add(total_lane, probabilities[0], total_lane)
        for current in total_lane:
            self.builder.move_byte(current, current + 8)
        self.builder.move_to(workspace.controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        for current, destination in zip(
            (cell + 27 * 8 for cell in total_lane), total, strict=True
        ):
            self.builder.move_byte(current, destination)
        self.builder.set_byte(token_id, 0)
        traveling.nonzero(total[0], total_nonzero)
        # A nonzero low byte is not equivalent to a nonzero word.  Fold all
        # bytes into the same flag without changing the total.
        for byte in total[1:]:
            with traveling.scratch() as byte_flag:
                traveling.nonzero(byte, byte_flag[0])

                def mark_total(program: BrainfuckBuilder) -> None:
                    program.set_byte(total_nonzero, 1)

                self.builder.if_nonzero_once(byte_flag[0], mark_total)

        def choose_from_distribution(program: BrainfuckBuilder) -> None:
            body_anchor = program.pointer
            traveling.rng_uniform(rng_state, uniform)
            traveling.fp_mul(uniform, total, random_value)
            traveling.copy_word(random_value, random_lane)
            traveling.clear_word(cumulative)
            traveling.set_byte(index_lane, 0)
            traveling.set_byte(chosen_lane, 0)
            traveling.set_byte(selected_lane, 26)
            self.builder.move_to(workspace.controls.start)
            for _ in range(27):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            self.builder.move_to(workspace.controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            traveling.word_add(cumulative, probabilities[0], cumulative)
            traveling.signed_less(random_lane, cumulative, less)

            def threshold_crossed(inner: BrainfuckBuilder) -> None:
                traveling.is_zero(chosen_lane, unchosen)

                def select(inner_select: BrainfuckBuilder) -> None:
                    traveling.copy_byte(index_lane, selected_lane)
                    traveling.set_byte(chosen_lane, 1)

                self.builder.if_nonzero_once(unchosen, select)

            self.builder.if_nonzero_once(less, threshold_crossed)
            self.builder.move_to(index_lane)
            self.builder.emit("+")
            for current in cumulative:
                self.builder.move_byte(current, current + 8)
            for current in random_lane:
                self.builder.move_byte(current, current + 8)
            for current in (index_lane, chosen_lane, selected_lane):
                self.builder.move_byte(current, current + 8)
            self.builder.move_to(workspace.controls.start + 8)
            self.builder.emit("]")
            self.builder.pointer = sentinel
            self.builder.move_byte(selected_lane + 27 * 8, token_id)
            self.builder.move_to(body_anchor)

        self.builder.if_nonzero_once(total_nonzero, choose_from_distribution)
        self.builder.move_to(anchor)
