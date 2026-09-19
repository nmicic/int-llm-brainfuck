#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Reusable exact Adam operations for Phase 2 training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from bfgen import BrainfuckBuilder
from bfops import (
    FP_PI_RAW,
    BFOperations,
    LinearScratchPool,
    StridedScratchPool,
    Word,
)
from layout import Region, TapeAllocator
from train_queue import emit_shift_left


ADAM_SERIAL_CONSTANTS = 10
ADAM_SERIAL_WORDS = 4 + ADAM_SERIAL_CONSTANTS
ADAM_SERIAL_BYTES = ADAM_SERIAL_WORDS * 8 + 7


@dataclass(frozen=True)
class AdamWorkspace:
    """Traveling scratch for a bounded contiguous optimizer block."""

    controls: Region
    scratch: Region
    max_count: int
    lane_count: int

    @property
    def lane_length(self) -> int:
        return self.max_count * 8 + 8


@dataclass(frozen=True)
class AdamSerialWorkspace:
    """Low fixed staging for a source-compact runtime tensor rotation."""

    region: Region

    def validate(self) -> None:
        if self.region.length < ADAM_SERIAL_BYTES:
            raise ValueError("serial Adam workspace is too short")

    def word(self, index: int) -> Word:
        if not 0 <= index < ADAM_SERIAL_WORDS:
            raise ValueError("serial Adam word index is out of range")
        start = self.region.start + index * 8
        return list(range(start, start + 8))

    @property
    def remaining(self) -> Word:
        start = self.region.start + ADAM_SERIAL_WORDS * 8
        return [start, start + 1]

    @property
    def following(self) -> Word:
        start = self.region.start + ADAM_SERIAL_WORDS * 8 + 2
        return [start, start + 1]

    @property
    def one(self) -> Word:
        start = self.region.start + ADAM_SERIAL_WORDS * 8 + 4
        return [start, start + 1]

    @property
    def run(self) -> int:
        return self.region.start + ADAM_SERIAL_WORDS * 8 + 6


class TrainingUpdateOperations:
    """Optimizer macros composed only from the gated Q16.48 substrate."""

    def __init__(self, builder: BrainfuckBuilder, tape: TapeAllocator) -> None:
        self.builder = builder
        scratch = tape.by_name("arith_scratch")
        self.pool = LinearScratchPool(scratch.start, scratch.length)
        self.ops = BFOperations(builder, self.pool)

    @staticmethod
    def _validate_word(word: Word, label: str) -> None:
        if len(word) != 8:
            raise ValueError(f"{label} must be a Q16.48 word")

    def adam_update_element(
        self,
        parameter: Word,
        gradient: Word,
        moment: Word,
        velocity: Word,
        learning_rate: Word,
        beta1: Word,
        beta2: Word,
        one_minus_beta1: Word,
        one_minus_beta2: Word,
        epsilon: Word,
        inverse_beta1_correction: Word,
        inverse_beta2_correction: Word,
        clip: Word,
        negative_clip: Word,
    ) -> None:
        """Update one parameter in the oracle's literal operation order."""
        self._adam_update_element(
            self.ops,
            parameter,
            gradient,
            moment,
            velocity,
            learning_rate,
            beta1,
            beta2,
            one_minus_beta1,
            one_minus_beta2,
            epsilon,
            inverse_beta1_correction,
            inverse_beta2_correction,
            clip,
            negative_clip,
        )

    def _move_word(self, source: Word, destination: Word) -> None:
        """Move one contiguous word with only one outer-anchor traversal."""
        self._validate_word(source, "serial Adam move source")
        self._validate_word(destination, "serial Adam move destination")
        self.builder.move_to(source[0])
        for offset, (source_cell, destination_cell) in enumerate(
            zip(source, destination, strict=True)
        ):
            self.builder.move_byte(source_cell, destination_cell)
            if offset + 1 < 8:
                self.builder.move_to(source_cell + 1)

    def adam_update_tensor_serial(
        self,
        parameters: Sequence[Word],
        gradients: Sequence[Word],
        moments: Sequence[Word],
        velocities: Sequence[Word],
        learning_rate: Word,
        beta1: Word,
        beta2: Word,
        one_minus_beta1: Word,
        one_minus_beta2: Word,
        epsilon: Word,
        inverse_beta1_correction: Word,
        inverse_beta2_correction: Word,
        clip: Word,
        negative_clip: Word,
        workspace: AdamSerialWorkspace,
        *,
        clear_workspace_after: bool = False,
    ) -> None:
        """Update one tensor through one exact fixed-address element body.

        The four state arrays rotate left once per runtime iteration.  Updated
        parameter, moment, and velocity words are appended at the tail while
        the cleared gradient tail remains zero.  After ``count`` rotations,
        every array is back in its original order.  The caller may reuse the
        staged constants across tensor calls.  Its final call must request a
        clear at the optimizer/forward lifetime boundary.
        """
        count = len(parameters)
        for values, label in (
            (parameters, "serial Adam parameters"),
            (gradients, "serial Adam gradients"),
            (moments, "serial Adam moments"),
            (velocities, "serial Adam velocities"),
        ):
            self._validate_contiguous(values, label)
            if len(values) != count:
                raise ValueError("serial Adam tensor lengths differ")
        if not 1 <= count <= 65_535:
            raise ValueError("serial Adam tensor count must fit in u16")
        workspace.validate()

        constant_sources = (
            learning_rate,
            beta1,
            beta2,
            one_minus_beta1,
            one_minus_beta2,
            epsilon,
            inverse_beta1_correction,
            inverse_beta2_correction,
            clip,
            negative_clip,
        )
        for word, label in zip(
            constant_sources,
            (
                "serial Adam learning rate",
                "serial Adam beta1",
                "serial Adam beta2",
                "serial Adam one-minus-beta1",
                "serial Adam one-minus-beta2",
                "serial Adam epsilon",
                "serial Adam inverse beta1 correction",
                "serial Adam inverse beta2 correction",
                "serial Adam clip",
                "serial Adam negative clip",
            ),
            strict=True,
        ):
            self._validate_word(word, label)

        anchor = self.builder.pointer
        staged = [workspace.word(index) for index in range(ADAM_SERIAL_WORDS)]
        for source, destination in zip(
            constant_sources, staged[4:], strict=True
        ):
            self.ops.copy_word(source, destination)
        self.builder.move_to(workspace.remaining[0])
        self.ops.set_word(workspace.remaining, count)
        self.ops.set_word(workspace.one, 1)
        self.builder.set_byte(workspace.run, 1)
        self.builder.move_to(workspace.run)
        self.builder.emit("[")
        self.builder.clear_here()

        for source, destination in zip(
            (parameters[0], gradients[0], moments[0], velocities[0]),
            staged[:4],
            strict=True,
        ):
            self._move_word(source, destination)
        self.builder.move_to(staged[0][0])
        self._adam_update_element(
            self.ops,
            staged[0],
            staged[1],
            staged[2],
            staged[3],
            *staged[4:],
        )

        tensor_regions = tuple(
            Region(
                f"serial_adam_{label}_view",
                values[0][0],
                count * 8,
                "Q16.48 words",
                "one optimizer tensor rotation",
            )
            for values, label in (
                (parameters, "parameters"),
                (gradients, "gradients"),
                (moments, "moments"),
                (velocities, "velocities"),
            )
        )
        for region in tensor_regions:
            emit_shift_left(self.builder, region, 8)
        for source, destination in (
            (staged[0], parameters[-1]),
            (staged[2], moments[-1]),
            (staged[3], velocities[-1]),
        ):
            self._move_word(source, destination)

        self.builder.move_to(workspace.remaining[0])
        self.ops.word_sub(
            workspace.remaining, workspace.one, workspace.following
        )
        self.ops.copy_word(workspace.following, workspace.remaining)
        self.ops.word_nonzero(workspace.remaining, workspace.run)
        self.builder.move_to(workspace.run)
        self.builder.emit("]")
        if clear_workspace_after:
            self.clear_serial_workspace(workspace)
        self.builder.move_to(anchor)
        if self.builder.pointer != anchor:
            raise AssertionError("serial Adam tensor update changed its anchor")

    def clear_serial_workspace(self, workspace: AdamSerialWorkspace) -> None:
        """Zero serial Adam state before its forward-lifetime overlay is reused."""
        workspace.validate()
        anchor = self.builder.pointer
        for cell in range(workspace.region.start, workspace.region.end):
            self.builder.move_to(cell)
            self.builder.clear_here()
        self.builder.move_to(anchor)
        if self.builder.pointer != anchor:
            raise AssertionError("serial Adam workspace clear changed its anchor")

    def cosine_learning_rate(
        self,
        step_index: Word,
        base_learning_rate: Word,
        output: Word,
        schedule_steps: int = 5_000,
        runtime_pi: Word | None = None,
    ) -> None:
        """Match the C trainer's integer-only cosine schedule call order."""
        for word, label in (
            (step_index, "schedule step"),
            (base_learning_rate, "base learning rate"),
            (output, "scheduled learning rate"),
        ):
            self._validate_word(word, label)
        if not 1 <= schedule_steps <= 32_767:
            raise ValueError("schedule denominator must fit signed Q16.48")
        if runtime_pi is not None:
            self._validate_word(runtime_pi, "runtime pi")

        anchor = self.builder.pointer
        with self.ops.scratch(11 * 8) as cells:
            cursor = 0

            def word8() -> list[int]:
                nonlocal cursor
                result = cells[cursor : cursor + 8]
                cursor += 8
                return result

            step_fixed = word8()
            steps_fixed = word8()
            pi = word8()
            numerator = word8()
            angle = word8()
            cosine = word8()
            sine = word8()
            one = word8()
            summed = word8()
            half = word8()
            factor = word8()

            self.ops.clear_word(step_fixed)
            self.ops.copy_byte(step_index[0], step_fixed[6])
            self.ops.copy_byte(step_index[1], step_fixed[7])
            self.ops.set_word(steps_fixed, schedule_steps * (1 << 48))
            if runtime_pi is None:
                self.ops.set_word(pi, FP_PI_RAW)
            else:
                self.ops.copy_word(runtime_pi, pi)
            self.ops.set_word(one, 1 << 48)
            self.ops.set_word(half, 1 << 47)
            self.ops.fp_mul(pi, step_fixed, numerator)
            self.ops.fp_div(numerator, steps_fixed, angle)
            self.ops.fp_sincos(angle, cosine, sine, pi)
            self.ops.word_add(one, cosine, summed)
            self.ops.fp_mul(half, summed, factor)
            self.ops.fp_mul(base_learning_rate, factor, output)
        self.builder.move_to(anchor)

    def _adam_update_element(
        self,
        operations: BFOperations,
        parameter: Word,
        gradient: Word,
        moment: Word,
        velocity: Word,
        learning_rate: Word,
        beta1: Word,
        beta2: Word,
        one_minus_beta1: Word,
        one_minus_beta2: Word,
        epsilon: Word,
        inverse_beta1_correction: Word,
        inverse_beta2_correction: Word,
        clip: Word,
        negative_clip: Word,
    ) -> None:
        operands = (
            (parameter, "Adam parameter"),
            (gradient, "Adam gradient"),
            (moment, "Adam moment"),
            (velocity, "Adam velocity"),
            (learning_rate, "Adam learning rate"),
            (beta1, "Adam beta1"),
            (beta2, "Adam beta2"),
            (one_minus_beta1, "Adam one-minus-beta1"),
            (one_minus_beta2, "Adam one-minus-beta2"),
            (epsilon, "Adam epsilon"),
            (inverse_beta1_correction, "Adam inverse beta1 correction"),
            (inverse_beta2_correction, "Adam inverse beta2 correction"),
            (clip, "Adam clip"),
            (negative_clip, "Adam negative clip"),
        )
        for word, label in operands:
            self._validate_word(word, label)

        anchor = self.builder.pointer
        with operations.scratch(15 * 8 + 2) as cells:
            cursor = 0

            def word8() -> list[int]:
                nonlocal cursor
                result = cells[cursor : cursor + 8]
                cursor += 8
                return result

            clipped_gradient = word8()
            decayed_moment = word8()
            gradient_moment = word8()
            next_moment = word8()
            gradient_square = word8()
            decayed_velocity = word8()
            gradient_velocity = word8()
            next_velocity = word8()
            corrected_moment = word8()
            corrected_velocity = word8()
            square_root = word8()
            denominator = word8()
            numerator = word8()
            update = word8()
            next_parameter = word8()
            above_clip, below_clip = cells[cursor : cursor + 2]

            operations.copy_word(gradient, clipped_gradient)
            operations.signed_less(clip, clipped_gradient, above_clip)

            def clamp_high(program: BrainfuckBuilder) -> None:
                operations.copy_word(clip, clipped_gradient)

            self.builder.if_nonzero_once(above_clip, clamp_high)
            operations.signed_less(
                clipped_gradient,
                negative_clip,
                below_clip,
            )

            def clamp_low(program: BrainfuckBuilder) -> None:
                operations.copy_word(negative_clip, clipped_gradient)

            self.builder.if_nonzero_once(below_clip, clamp_low)

            operations.fp_mul(beta1, moment, decayed_moment)
            operations.fp_mul(
                one_minus_beta1,
                clipped_gradient,
                gradient_moment,
            )
            operations.word_add(decayed_moment, gradient_moment, next_moment)
            operations.copy_word(next_moment, moment)

            operations.fp_mul(
                clipped_gradient,
                clipped_gradient,
                gradient_square,
            )
            operations.fp_mul(beta2, velocity, decayed_velocity)
            operations.fp_mul(
                one_minus_beta2,
                gradient_square,
                gradient_velocity,
            )
            operations.word_add(
                decayed_velocity,
                gradient_velocity,
                next_velocity,
            )
            operations.copy_word(next_velocity, velocity)

            operations.fp_mul(
                moment,
                inverse_beta1_correction,
                corrected_moment,
            )
            operations.fp_mul(
                velocity,
                inverse_beta2_correction,
                corrected_velocity,
            )
            operations.fp_sqrt_fast(corrected_velocity, square_root)
            operations.word_add(square_root, epsilon, denominator)
            operations.fp_mul(learning_rate, corrected_moment, numerator)
            operations.fp_div(numerator, denominator, update)
            operations.word_sub(parameter, update, next_parameter)
            operations.copy_word(next_parameter, parameter)
            operations.clear_word(gradient)
        self.builder.move_to(anchor)

    @staticmethod
    def _validate_contiguous(words: Sequence[Word], label: str) -> None:
        if not words or any(len(word) != 8 for word in words):
            raise ValueError(f"{label} must contain Q16.48 words")
        cells = [cell for word in words for cell in word]
        if cells != list(range(cells[0], cells[0] + len(cells))):
            raise ValueError(f"{label} must be contiguous")

    def adam_update_block(
        self,
        parameters: Sequence[Word],
        gradients: Sequence[Word],
        moments: Sequence[Word],
        velocities: Sequence[Word],
        learning_rate: Word,
        beta1: Word,
        beta2: Word,
        one_minus_beta1: Word,
        one_minus_beta2: Word,
        epsilon: Word,
        inverse_beta1_correction: Word,
        inverse_beta2_correction: Word,
        clip: Word,
        negative_clip: Word,
        workspace: AdamWorkspace,
    ) -> None:
        """Update one contiguous block through a single runtime loop."""
        count = len(parameters)
        for values, label in (
            (parameters, "Adam parameters"),
            (gradients, "Adam gradients"),
            (moments, "Adam moments"),
            (velocities, "Adam velocities"),
        ):
            self._validate_contiguous(values, label)
            if len(values) != count:
                raise ValueError("Adam block vector lengths differ")
        if not 1 <= count <= workspace.max_count:
            raise ValueError("Adam block exceeds its workspace")
        if workspace.controls.length < workspace.max_count * 8 + 8:
            raise ValueError("Adam controls are too short")
        if workspace.scratch.length != (
            workspace.lane_count * workspace.lane_length
        ):
            raise ValueError("invalid Adam traveling scratch")

        anchor = self.builder.pointer
        pool = StridedScratchPool(
            workspace.scratch.start,
            workspace.lane_length,
            workspace.lane_count,
        )
        constant_sources = (
            learning_rate,
            beta1,
            beta2,
            one_minus_beta1,
            one_minus_beta2,
            epsilon,
            inverse_beta1_correction,
            inverse_beta2_correction,
            clip,
            negative_clip,
        )
        constant_lanes = tuple(pool.allocate(8) for _ in constant_sources)
        traveling = BFOperations(self.builder, pool)
        for source, destination in zip(
            constant_sources,
            constant_lanes,
            strict=True,
        ):
            traveling.copy_word(source, destination)

        self.builder.move_to(workspace.controls.start)
        for _ in range(count):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        sentinel = workspace.controls.start + count * 8
        self.builder.move_to(workspace.controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        self._adam_update_element(
            traveling,
            parameters[0],
            gradients[0],
            moments[0],
            velocities[0],
            *constant_lanes,
        )
        for word in constant_lanes:
            for current in word:
                self.builder.move_byte(current, current + 8)
        self.builder.move_to(workspace.controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel
        self.builder.move_to(anchor)
