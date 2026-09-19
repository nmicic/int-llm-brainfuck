#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Reusable two-phase backward operations for Phase 2 training."""

from __future__ import annotations

from collections.abc import Sequence

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool, StridedScratchPool, Word
from layout import Region, TapeAllocator
from modelops import DynamicAttentionWorkspace, SamplingWorkspace
from train_forward import WideMatrixWorkspace


FP_ONE = 1 << 48


class TrainingBackwardOperations:
    """Exact training-backward macros composed from the gated substrate."""

    def __init__(self, builder: BrainfuckBuilder, tape: TapeAllocator) -> None:
        self.builder = builder
        scratch = tape.by_name("arith_scratch")
        self.pool = LinearScratchPool(scratch.start, scratch.length)
        self.ops = BFOperations(builder, self.pool)

    @staticmethod
    def _validate_words(words: Sequence[Word], count: int, label: str) -> None:
        if len(words) != count or any(len(word) != 8 for word in words):
            raise ValueError(f"{label} must contain {count} Q16.48 words")

    @staticmethod
    def _validate_workspace(
        workspace: WideMatrixWorkspace,
        nout: int,
        nin: int,
    ) -> None:
        if workspace.nin != nin or nout > workspace.max_nout:
            raise ValueError("wide backward operation exceeds its workspace")
        row_stride = workspace.row_stride
        required_controls = row_stride * nout + 1
        if (
            workspace.outer_controls.length < required_controls
            or workspace.inner_controls.length < required_controls
        ):
            raise ValueError("wide backward controls are too short")
        required_scratch = (
            workspace.lane_count * workspace.lane_length
            + row_stride * (workspace.max_nout + 1)
        )
        required_outputs = row_stride * workspace.max_nout + 8
        if (
            workspace.scratch.length < required_scratch
            or workspace.row_outputs.length < required_outputs
        ):
            raise ValueError("wide backward scratch is too short")

    def _replicate_output_gradient(
        self,
        output_gradient: Sequence[Word],
        nout: int,
        nin: int,
        workspace: WideMatrixWorkspace,
        traveling: BFOperations,
    ) -> Word:
        """Replicate each dout word across its contiguous matrix row."""
        row_stride = workspace.row_stride
        for row, word in enumerate(output_gradient):
            row_start = workspace.row_outputs.start + row * row_stride
            row_word = list(range(row_start, row_start + 8))
            self.ops.copy_word(word, row_word)
            replication_control = (
                workspace.inner_controls.start + row * row_stride
            )
            self.builder.move_to(replication_control)
            for _ in range(nin - 1):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            self.builder.move_to(replication_control)
            self.builder.emit("[")
            self.builder.emit("-")
            traveling.copy_word(row_word, [cell + 8 for cell in row_word])
            self.builder.move_to(replication_control + 8)
            self.builder.emit("]")
            self.builder.pointer = replication_control + 8 * (nin - 1)
        return list(
            range(
                workspace.row_outputs.start,
                workspace.row_outputs.start + 8,
            )
        )

    def wide_linear_backward_input(
        self,
        weights: Sequence[Word],
        output_gradient: Sequence[Word],
        nout: int,
        nin: int,
        input_gradient: Sequence[Word],
        workspace: WideMatrixWorkspace,
    ) -> None:
        """Accumulate W-transpose times dout in canonical column/row order."""
        self._validate_words(weights, nout * nin, "backward-input weights")
        self._validate_words(
            output_gradient, nout, "backward-input output gradient"
        )
        self._validate_words(
            input_gradient, nin, "backward-input input gradient"
        )
        self._validate_workspace(workspace, nout, nin)
        anchor = self.builder.pointer
        row_stride = workspace.row_stride
        pool = StridedScratchPool(
            workspace.scratch.start,
            workspace.lane_length,
            workspace.lane_count,
        )
        accumulator = pool.allocate(8)
        product = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)
        output_replica = self._replicate_output_gradient(
            output_gradient,
            nout,
            nin,
            workspace,
            traveling,
        )

        self.builder.move_to(workspace.outer_controls.start)
        for _ in range(nin):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        outer_sentinel = workspace.outer_controls.start + nin * 8
        self.builder.move_to(workspace.outer_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.clear_word(accumulator)

        self.builder.move_to(workspace.inner_controls.start)
        for _ in range(nout):
            self.builder.emit("+" + ">" * row_stride)
            self.builder.pointer += row_stride
        inner_sentinel = workspace.inner_controls.start + nout * row_stride
        self.builder.move_to(workspace.inner_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.fp_mul(output_replica, weights[0], product)
        traveling.word_add(accumulator, product, accumulator)
        for current in accumulator:
            self.builder.move_byte(current, current + row_stride)
        self.builder.move_to(workspace.inner_controls.start + row_stride)
        self.builder.emit("]")
        self.builder.pointer = inner_sentinel

        traveling.word_add(
            input_gradient[0],
            [cell + nout * row_stride for cell in accumulator],
            input_gradient[0],
        )
        self.builder.move_to(workspace.outer_controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = outer_sentinel
        self.builder.move_to(anchor)

    def wide_linear_backward_weights(
        self,
        source: Sequence[Word],
        output_gradient: Sequence[Word],
        nout: int,
        nin: int,
        weight_gradient: Sequence[Word],
        workspace: WideMatrixWorkspace,
    ) -> None:
        """Accumulate the canonical dout outer source weight gradient."""
        self._validate_words(source, nin, "backward-weight input")
        self._validate_words(
            output_gradient, nout, "backward-weight output gradient"
        )
        self._validate_words(
            weight_gradient,
            nout * nin,
            "backward-weight gradient",
        )
        self._validate_workspace(workspace, nout, nin)
        anchor = self.builder.pointer
        row_stride = workspace.row_stride
        pool = StridedScratchPool(
            workspace.scratch.start,
            workspace.lane_length,
            workspace.lane_count,
        )
        activation = pool.allocate(8)
        product = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)

        for column, word in enumerate(source):
            for byte, lane in zip(word, activation, strict=True):
                self.ops.copy_byte(byte, lane + 8 * column)
        output_replica = self._replicate_output_gradient(
            output_gradient,
            nout,
            nin,
            workspace,
            traveling,
        )

        self.builder.move_to(workspace.outer_controls.start)
        for _ in range(nout):
            self.builder.emit("+" + ">" * row_stride)
            self.builder.pointer += row_stride
        outer_sentinel = workspace.outer_controls.start + nout * row_stride
        self.builder.move_to(workspace.outer_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")

        self.builder.move_to(workspace.inner_controls.start)
        for _ in range(nin):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        inner_sentinel = workspace.inner_controls.start + row_stride
        self.builder.move_to(workspace.inner_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.fp_mul(output_replica, activation, product)
        traveling.word_add(weight_gradient[0], product, weight_gradient[0])
        self.builder.move_to(workspace.inner_controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = inner_sentinel

        for current in reversed(activation):
            for column in range(nin):
                self.builder.move_byte(
                    current + 8 * column,
                    current + row_stride + 8 * column,
                )
        self.builder.move_to(workspace.outer_controls.start + row_stride)
        self.builder.emit("]")
        self.builder.pointer = outer_sentinel
        self.builder.move_to(anchor)

    def rmsnorm_backward(
        self,
        source: Sequence[Word],
        scale: Word,
        mean_epsilon: Word,
        output_gradient: Sequence[Word],
        input_gradient: Sequence[Word],
        controls: Region,
        lanes: Region,
        lane_length: int,
        lane_count: int,
    ) -> None:
        """Accumulate the oracle's overflow-safe RMSNorm backward formula."""
        for values, label in (
            (source, "RMS backward source"),
            (output_gradient, "RMS backward output gradient"),
            (input_gradient, "RMS backward input gradient"),
        ):
            self._validate_words(values, 32, label)
        if len(scale) != 8 or len(mean_epsilon) != 8:
            raise ValueError("RMS backward state must contain Q16.48 words")
        if controls.length < 264 or lanes.length != lane_length * lane_count:
            raise ValueError("invalid RMS backward workspace")

        anchor = self.builder.pointer
        with self.ops.scratch(40) as fixed:
            dot = fixed[0:8]
            n_word = fixed[8:16]
            nms = fixed[16:24]
            one = fixed[24:32]
            inverse_nms = fixed[32:40]
            pool = StridedScratchPool(lanes.start, lane_length, lane_count)
            product = pool.allocate(8)
            accumulator = pool.allocate(8)
            continuation = pool.allocate(1)[0]
            dot_lane = pool.allocate(8)
            inverse_lane = pool.allocate(8)
            scale_lane = pool.allocate(8)
            inner_term = pool.allocate(8)
            term = pool.allocate(8)
            scaled = pool.allocate(8)
            difference = pool.allocate(8)
            traveling = BFOperations(self.builder, pool)

            traveling.clear_word(accumulator)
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
            traveling.fp_mul(output_gradient[0], source[0], product)
            traveling.word_add(accumulator, product, accumulator)

            def carry_dot(program: BrainfuckBuilder) -> None:
                for current in accumulator:
                    program.move_byte(current, current + 8)

            self.builder.if_nonzero_once(continuation, carry_dot)
            self.builder.move_to(controls.start + 8)
            self.builder.emit("]")
            self.builder.pointer = sentinel
            for current, destination in zip(
                (cell + 31 * 8 for cell in accumulator),
                dot,
                strict=True,
            ):
                self.builder.move_byte(current, destination)

            self.ops.set_word(n_word, 32 * FP_ONE)
            self.ops.fp_mul(n_word, mean_epsilon, nms)
            self.ops.set_word(one, FP_ONE)
            self.ops.fp_div(one, nms, inverse_nms)
            traveling.copy_word(dot, dot_lane)
            traveling.copy_word(inverse_nms, inverse_lane)
            traveling.copy_word(scale, scale_lane)

            self.builder.move_to(controls.start)
            for _ in range(32):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            self.builder.move_to(controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            traveling.fp_mul(source[0], dot_lane, inner_term)
            traveling.fp_mul(inverse_lane, inner_term, term)
            traveling.fp_mul(scale_lane, output_gradient[0], scaled)
            traveling.word_sub(scaled, term, difference)
            traveling.word_add(input_gradient[0], difference, input_gradient[0])
            for word in (dot_lane, inverse_lane, scale_lane):
                for current in word:
                    self.builder.move_byte(current, current + 8)
            self.builder.move_to(controls.start + 8)
            self.builder.emit("]")
            self.builder.pointer = sentinel
        self.builder.move_to(anchor)

    def relu_backward(
        self,
        pre_activation: Sequence[Word],
        output_gradient: Sequence[Word],
        input_gradient: Sequence[Word],
        controls: Region,
        lanes: Region,
        lane_length: int,
        lane_count: int,
    ) -> None:
        """Apply the oracle's strictly-positive ReLU derivative."""
        count = len(pre_activation)
        for values, label in (
            (pre_activation, "ReLU pre-activation"),
            (output_gradient, "ReLU output gradient"),
            (input_gradient, "ReLU input gradient"),
        ):
            self._validate_words(values, count, label)
        if count <= 0 or controls.length < count * 8 + 8:
            raise ValueError("ReLU-backward controls are too short")
        if lanes.length != lane_length * lane_count:
            raise ValueError("invalid ReLU-backward scratch workspace")

        anchor = self.builder.pointer
        pool = StridedScratchPool(lanes.start, lane_length, lane_count)
        zero = pool.allocate(8)
        positive = pool.allocate(1)[0]
        traveling = BFOperations(self.builder, pool)
        self.builder.move_to(controls.start)
        for _ in range(count):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        sentinel = controls.start + count * 8
        self.builder.move_to(controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.clear_word(input_gradient[0])
        traveling.clear_word(zero)
        traveling.signed_less(zero, pre_activation[0], positive)

        def copy_positive_gradient(program: BrainfuckBuilder) -> None:
            traveling.copy_word(output_gradient[0], input_gradient[0])

        self.builder.if_nonzero_once(positive, copy_positive_gradient)
        self.builder.move_to(controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        self.builder.move_to(anchor)

    def probability_loss_gradient(
        self,
        probabilities: Sequence[Word],
        one_hot: Sequence[Word],
        inverse_length: Word,
        output: Sequence[Word],
        workspace: SamplingWorkspace,
    ) -> None:
        """Compute `(probabilities - one_hot) * inverse_length` in order."""
        count = len(probabilities)
        for values, label in (
            (probabilities, "loss probabilities"),
            (one_hot, "loss one-hot vector"),
            (output, "loss gradient"),
        ):
            self._validate_words(values, count, label)
        if len(inverse_length) != 8 or count <= 0:
            raise ValueError("invalid loss-gradient operands")
        if workspace.controls.length < count * 8 + 8:
            raise ValueError("loss-gradient controls are too short")
        if workspace.lanes.length != (
            workspace.lane_count * workspace.lane_length
        ):
            raise ValueError("invalid loss-gradient scratch workspace")

        anchor = self.builder.pointer
        pool = StridedScratchPool(
            workspace.lanes.start,
            workspace.lane_length,
            workspace.lane_count,
        )
        inverse_lane = pool.allocate(8)
        difference = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)
        traveling.copy_word(inverse_length, inverse_lane)
        self.builder.move_to(workspace.controls.start)
        for _ in range(count):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        sentinel = workspace.controls.start + count * 8
        self.builder.move_to(workspace.controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.word_sub(probabilities[0], one_hot[0], difference)
        traveling.fp_mul(difference, inverse_lane, output[0])
        for current in inverse_lane:
            self.builder.move_byte(current, current + 8)
        self.builder.move_to(workspace.controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        self.builder.move_to(anchor)

    def attention_backward(
        self,
        position: int,
        output_gradient: Sequence[Word],
        query: Sequence[Word],
        keys: Sequence[Word],
        values: Sequence[Word],
        attention_weights: Sequence[Word],
        query_gradient: Sequence[Word],
        key_gradient: Sequence[Word],
        value_gradient: Sequence[Word],
        workspace: DynamicAttentionWorkspace,
        d_al_replicas: Region,
    ) -> None:
        """Canonical causal-attention backward for one runtime position."""
        for vector, count, label in (
            (output_gradient, 32, "attention output gradient"),
            (query, 32, "attention query"),
            (keys, 256, "attention keys"),
            (values, 256, "attention values"),
            (attention_weights, 32, "attention weights"),
            (query_gradient, 32, "attention query gradient"),
            (key_gradient, 256, "attention key gradient"),
            (value_gradient, 256, "attention value gradient"),
        ):
            self._validate_words(vector, count, label)
        combined_span = 8 * workspace.sequence_stride + workspace.head_stride
        for region in (
            workspace.sequence_controls,
            workspace.inner_controls,
            workspace.active_flags,
            workspace.scores,
            workspace.weights,
            d_al_replicas,
        ):
            if region.length < combined_span:
                raise ValueError("attention-backward sequence workspace is too short")
        if workspace.head_controls.length < 4 * workspace.head_stride + 1:
            raise ValueError("attention-backward head controls are too short")
        if workspace.q_replica.length < combined_span + workspace.sequence_stride:
            raise ValueError("attention-backward Q replica is too short")
        if workspace.scratch.length < (
            workspace.lane_count * workspace.lane_length
            + combined_span
            + workspace.sequence_stride
        ):
            raise ValueError("attention-backward scratch is too short")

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
        weight_lane = pool.allocate(8)
        first_product = pool.allocate(8)
        second_product = pool.allocate(8)
        d_aw_accumulator = pool.allocate(8)
        dot_product = pool.allocate(8)
        dot_accumulator = pool.allocate(8)
        dot = pool.allocate(8)
        dot_lane = pool.allocate(8)
        difference = pool.allocate(8)
        d_al_value = pool.allocate(8)
        scale = pool.allocate(8)
        scaled_product = pool.allocate(8)
        query_accumulator = pool.allocate(8)
        traveling = BFOperations(self.builder, pool)

        for head in range(4):
            for source in range(8):
                target = (
                    workspace.weights.start
                    + head * workspace.head_stride
                    + source * workspace.sequence_stride
                )
                self.ops.copy_word(
                    attention_weights[head * 8 + source],
                    list(range(target, target + 8)),
                )
        for word in query_gradient:
            self.ops.clear_word(word)

        def initialize_active_flags() -> None:
            for source_index in range(8):
                traveling.set_byte(constant, source_index)
                traveling.unsigned_less([position_lane], [constant], less)
                traveling.is_zero(less, active)
                self.builder.move_byte(
                    active,
                    workspace.active_flags.start
                    + source_index * workspace.sequence_stride,
                )

        def initialize_sequence_controls() -> int:
            self.builder.move_to(workspace.sequence_controls.start)
            for _ in range(8):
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

        # d_aw and dv.  The source loop is outside the head-element loop, but
        # each d_aw accumulation still visits j=0..7 in the oracle order.
        for element in range(8):
            target = workspace.q_replica.start + element * 8
            traveling.copy_word(
                output_gradient[element],
                list(range(target, target + 8)),
            )
        initialize_active_flags()
        sequence_sentinel = initialize_sequence_controls()
        self.builder.move_to(workspace.sequence_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        d_aw = list(range(workspace.scores.start, workspace.scores.start + 8))
        weight = list(
            range(workspace.weights.start, workspace.weights.start + 8)
        )
        traveling.clear_word(d_aw)

        def accumulate_d_aw_and_dv(program: BrainfuckBuilder) -> None:
            body_anchor = program.pointer
            traveling.copy_word(weight, weight_lane)
            traveling.clear_word(d_aw_accumulator)
            self.builder.move_to(workspace.inner_controls.start)
            for _ in range(8):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            inner_sentinel = workspace.inner_controls.start + workspace.head_stride
            self.builder.move_to(workspace.inner_controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            qrep_word = list(
                range(workspace.q_replica.start, workspace.q_replica.start + 8)
            )
            traveling.fp_mul(qrep_word, values[0], first_product)
            traveling.word_add(
                d_aw_accumulator,
                first_product,
                d_aw_accumulator,
            )
            traveling.fp_mul(weight_lane, qrep_word, second_product)
            traveling.word_add(value_gradient[0], second_product, value_gradient[0])
            for current in d_aw_accumulator:
                self.builder.move_byte(current, current + 8)
            for current in weight_lane:
                self.builder.move_byte(current, current + 8)
            self.builder.move_to(workspace.inner_controls.start + 8)
            self.builder.emit("]")
            self.builder.pointer = inner_sentinel
            for current, destination in zip(
                (cell + workspace.head_stride for cell in d_aw_accumulator),
                d_aw,
                strict=True,
            ):
                self.builder.move_byte(current, destination)
            self.builder.move_to(body_anchor)

        self.builder.if_nonzero_once(
            workspace.active_flags.start,
            accumulate_d_aw_and_dv,
        )
        for byte in range(workspace.head_stride):
            self.builder.move_byte(
                workspace.q_replica.start + byte,
                workspace.q_replica.start + workspace.sequence_stride + byte,
            )
        self.builder.move_to(
            workspace.sequence_controls.start + workspace.sequence_stride
        )
        self.builder.emit("]")
        self.builder.pointer = sequence_sentinel

        # dot = sum_s d_aw[s] * attention_weight[s].
        initialize_active_flags()
        dot_sentinel = initialize_sequence_controls()
        traveling.clear_word(dot_accumulator)
        self.builder.move_to(workspace.sequence_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")

        def accumulate_softmax_dot(program: BrainfuckBuilder) -> None:
            traveling.fp_mul(d_aw, weight, dot_product)
            traveling.word_add(dot_accumulator, dot_product, dot_accumulator)

        self.builder.if_nonzero_once(
            workspace.active_flags.start,
            accumulate_softmax_dot,
        )
        for current in reversed(dot_accumulator):
            self.builder.move_byte(
                current,
                current + workspace.sequence_stride,
            )
        self.builder.move_to(
            workspace.sequence_controls.start + workspace.sequence_stride
        )
        self.builder.emit("]")
        self.builder.pointer = dot_sentinel
        for current, destination in zip(
            (cell + 8 * workspace.sequence_stride for cell in dot_accumulator),
            dot,
            strict=True,
        ):
            self.builder.move_byte(current, destination)

        # d_al[s] and eight replicas for the following head-element loop.
        initialize_active_flags()
        d_al_sentinel = initialize_sequence_controls()
        traveling.copy_word(dot, dot_lane)
        self.builder.move_to(workspace.sequence_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        d_al_words = [
            list(
                range(
                    d_al_replicas.start + element * 8,
                    d_al_replicas.start + (element + 1) * 8,
                )
            )
            for element in range(8)
        ]
        for replica in d_al_words:
            traveling.clear_word(replica)

        def compute_d_al(program: BrainfuckBuilder) -> None:
            traveling.word_sub(d_aw, dot_lane, difference)
            traveling.fp_mul(weight, difference, d_al_value)
            for replica in d_al_words:
                traveling.copy_word(d_al_value, replica)

        self.builder.if_nonzero_once(
            workspace.active_flags.start,
            compute_d_al,
        )
        for current in dot_lane:
            self.builder.move_byte(current, current + workspace.sequence_stride)
        self.builder.move_to(
            workspace.sequence_controls.start + workspace.sequence_stride
        )
        self.builder.emit("]")
        self.builder.pointer = d_al_sentinel

        # dq and dk, source-major then head-element-major as in the oracle.
        for element in range(8):
            target = workspace.q_replica.start + element * 8
            traveling.copy_word(
                query[element],
                list(range(target, target + 8)),
            )
            traveling.clear_word(
                [cell + element * 8 for cell in query_accumulator]
            )
        traveling.set_word(scale, 99_516_432_383_215)
        for element in range(1, 8):
            traveling.copy_word(
                scale,
                [cell + element * 8 for cell in scale],
            )
        initialize_active_flags()
        gradient_sentinel = initialize_sequence_controls()
        self.builder.move_to(workspace.sequence_controls.start)
        self.builder.emit("[")
        self.builder.emit("-")

        def accumulate_query_and_key(program: BrainfuckBuilder) -> None:
            body_anchor = program.pointer
            self.builder.move_to(workspace.inner_controls.start)
            for _ in range(8):
                self.builder.emit("+" + ">" * 8)
                self.builder.pointer += 8
            inner_sentinel = workspace.inner_controls.start + workspace.head_stride
            self.builder.move_to(workspace.inner_controls.start)
            self.builder.emit("[")
            self.builder.emit("-")
            qrep_word = list(
                range(workspace.q_replica.start, workspace.q_replica.start + 8)
            )
            d_al_word = list(
                range(d_al_replicas.start, d_al_replicas.start + 8)
            )
            traveling.fp_mul(d_al_word, keys[0], first_product)
            traveling.fp_mul(first_product, scale, scaled_product)
            traveling.word_add(
                query_accumulator,
                scaled_product,
                query_accumulator,
            )
            traveling.fp_mul(d_al_word, qrep_word, second_product)
            traveling.fp_mul(second_product, scale, scaled_product)
            traveling.word_add(
                key_gradient[0],
                scaled_product,
                key_gradient[0],
            )
            self.builder.move_to(workspace.inner_controls.start + 8)
            self.builder.emit("]")
            self.builder.pointer = inner_sentinel
            self.builder.move_to(body_anchor)

        self.builder.if_nonzero_once(
            workspace.active_flags.start,
            accumulate_query_and_key,
        )
        for byte in range(workspace.head_stride):
            self.builder.move_byte(
                workspace.q_replica.start + byte,
                workspace.q_replica.start + workspace.sequence_stride + byte,
            )
        for byte_lane in reversed(query_accumulator):
            for element in range(8):
                self.builder.move_byte(
                    byte_lane + element * 8,
                    byte_lane + workspace.sequence_stride + element * 8,
                )
        for byte_lane in reversed(scale):
            for element in range(8):
                self.builder.move_byte(
                    byte_lane + element * 8,
                    byte_lane + workspace.sequence_stride + element * 8,
                )
        self.builder.move_to(
            workspace.sequence_controls.start + workspace.sequence_stride
        )
        self.builder.emit("]")
        self.builder.pointer = gradient_sentinel
        for element in range(8):
            for byte_lane, destination in zip(
                query_accumulator,
                query_gradient[element],
                strict=True,
            ):
                self.builder.move_byte(
                    byte_lane
                    + 8 * workspace.sequence_stride
                    + element * 8,
                    destination,
                )

        self.builder.move_byte(
            position_lane,
            position_lane + workspace.head_stride,
        )
        self.builder.move_to(
            workspace.head_controls.start + workspace.head_stride
        )
        self.builder.emit("]")
        self.builder.pointer = head_sentinel
        self.builder.move_to(anchor)
