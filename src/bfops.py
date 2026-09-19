#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exact little-endian integer operations emitted as ordinary Brainfuck."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from bfgen import BrainfuckBuilder


Word = Sequence[int]

FP_ONE_RAW = 1 << 48
FP_LN2_RAW = 195_103_586_505_167
FP_PI_RAW = 884_279_719_003_552
FP_CORDIC_GAIN_RAW = 170_926_505_739_103
FP_CORDIC_ANGLES_RAW = (
    221_069_929_750_888,
    130_505_199_945_452,
    68_955_363_498_242,
    35_002_819_193_904,
    17_569_333_089_920,
    8_793_231_387_229,
    4_397_688_649_582,
    2_198_978_517_948,
    1_099_506_035_422,
    549_755_114_839,
    274_877_819_563,
    137_438_942_550,
    68_719_475_371,
    34_359_738_198,
    17_179_869_163,
    8_589_934_590,
    4_294_967_296,
    2_147_483_648,
    1_073_741_824,
    536_870_912,
    268_435_456,
    134_217_728,
    67_108_864,
    33_554_432,
    16_777_216,
    8_388_608,
    4_194_304,
    2_097_152,
    1_048_576,
    524_288,
    262_144,
    131_072,
    65_536,
    32_768,
    16_384,
    8_192,
    4_096,
    2_048,
    1_024,
    512,
    256,
    128,
    64,
    32,
    16,
    8,
    4,
    2,
)


@dataclass
class LinearScratchPool:
    start: int
    length: int

    def __post_init__(self) -> None:
        self.cursor = self.start
        self.end = self.start + self.length

    def mark(self) -> int:
        return self.cursor

    def reset(self, mark: int) -> None:
        if not self.start <= mark <= self.cursor:
            raise ValueError("invalid scratch reset")
        self.cursor = mark

    def allocate(self, count: int = 1) -> list[int]:
        if count < 0 or self.cursor + count > self.end:
            raise ValueError("Brainfuck arithmetic scratch exhausted")
        result = list(range(self.cursor, self.cursor + count))
        self.cursor += count
        return result


@dataclass
class StridedScratchPool:
    """Logical scratch cells stored as parallel lanes for traveling loops."""

    start: int
    lane_length: int
    lane_count: int

    def __post_init__(self) -> None:
        if self.lane_length <= 0 or self.lane_count <= 0:
            raise ValueError("invalid strided scratch geometry")
        self.cursor = 0

    def mark(self) -> int:
        return self.cursor

    def reset(self, mark: int) -> None:
        if not 0 <= mark <= self.cursor:
            raise ValueError("invalid strided scratch reset")
        self.cursor = mark

    def allocate(self, count: int = 1) -> list[int]:
        if count < 0 or self.cursor + count > self.lane_count:
            raise ValueError("strided Brainfuck scratch exhausted")
        result = [
            self.start + lane * self.lane_length
            for lane in range(self.cursor, self.cursor + count)
        ]
        self.cursor += count
        return result


class BFOperations:
    """Macro library. Every public operation returns to its entry pointer."""

    def __init__(self, builder: BrainfuckBuilder, pool: LinearScratchPool) -> None:
        self.builder = builder
        self.pool = pool

    @contextmanager
    def scratch(self, count: int = 1) -> Iterator[list[int]]:
        mark = self.pool.mark()
        cells = self.pool.allocate(count)
        try:
            yield cells
        finally:
            self.pool.reset(mark)

    def clear_word(self, word: Word) -> None:
        anchor = self.builder.pointer
        for cell in word:
            self.builder.move_to(cell)
            self.builder.clear_here()
        self.builder.move_to(anchor)

    def set_byte(self, cell: int, value: int) -> None:
        self.builder.set_byte(cell, value)

    def copy_byte(self, source: int, destination: int) -> None:
        anchor = self.builder.pointer
        with self.scratch() as temporary:
            self.builder.copy_byte(source, destination, temporary[0])
        if self.builder.pointer != anchor:
            raise AssertionError("copy_byte pointer drift")

    def copy_add_byte(self, source: int, destination: int) -> None:
        """Add a byte to destination while preserving the source."""
        anchor = self.builder.pointer
        with self.scratch() as temporary:
            temp = temporary[0]
            self.builder.clear(temp)
            self.builder.move_to(source)
            self.builder.emit("[")
            self.builder.emit("-")
            self.builder.move_to(destination)
            self.builder.emit("+")
            self.builder.move_to(temp)
            self.builder.emit("+")
            self.builder.move_to(source)
            self.builder.emit("]")
            self.builder.move_to(temp)
            self.builder.emit("[")
            self.builder.emit("-")
            self.builder.move_to(source)
            self.builder.emit("+")
            self.builder.move_to(temp)
            self.builder.emit("]")
            self.builder.move_to(anchor)
        if self.builder.pointer != anchor:
            raise AssertionError("copy_add_byte pointer drift")

    def copy_word(self, source: Word, destination: Word) -> None:
        if len(source) != len(destination):
            raise ValueError("word copy width mismatch")
        anchor = self.builder.pointer
        if list(source) == list(destination):
            return
        for left, right in zip(source, destination, strict=True):
            self.copy_byte(left, right)
        if self.builder.pointer != anchor:
            raise AssertionError("copy_word pointer drift")

    def set_word(self, word: Word, value: int) -> None:
        anchor = self.builder.pointer
        modulus = 1 << (8 * len(word))
        encoded = value % modulus
        for index, cell in enumerate(word):
            self.builder.set_byte(cell, (encoded >> (8 * index)) & 0xFF)
        self.builder.move_to(anchor)

    def nonzero(self, source: int, output: int) -> None:
        """Set output to one iff source is nonzero, preserving source."""
        anchor = self.builder.pointer
        with self.scratch() as temporary:
            temp = temporary[0]
            self.copy_byte(source, temp)
            self.builder.set_byte(output, 0)

            def mark(program: BrainfuckBuilder) -> None:
                program.set_byte(output, 1)

            self.builder.if_nonzero_once(temp, mark)
        self.builder.move_to(anchor)

    def is_zero(self, source: int, output: int) -> None:
        anchor = self.builder.pointer
        with self.scratch() as flag:
            self.builder.set_byte(output, 1)
            self.nonzero(source, flag[0])

            def clear(program: BrainfuckBuilder) -> None:
                program.set_byte(output, 0)

            self.builder.if_nonzero_once(flag[0], clear)
        self.builder.move_to(anchor)

    def word_nonzero(self, source: Word, output: int) -> None:
        """Set output to one iff any byte in source is nonzero."""
        if not source:
            raise ValueError("word_nonzero requires a nonempty word")
        anchor = self.builder.pointer
        with self.scratch() as active_cell:
            active = active_cell[0]
            self.builder.set_byte(output, 0)
            for byte in source:
                self.nonzero(byte, active)

                def mark(program: BrainfuckBuilder) -> None:
                    program.set_byte(output, 1)

                self.builder.if_nonzero_once(active, mark)
        self.builder.move_to(anchor)

    def byte_difference(self, left: int, right: int, output: int) -> None:
        """Set output to (left-right) modulo 256, preserving inputs."""
        anchor = self.builder.pointer
        with self.scratch() as counter_cell:
            counter = counter_cell[0]
            self.copy_byte(left, output)
            self.copy_byte(right, counter)
            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.builder.move_to(output)
            self.builder.emit("-")
            self.builder.move_to(counter)
            self.builder.emit("]")
            self.builder.move_to(anchor)

    def byte_equal_constant(self, source: int, value: int, output: int) -> None:
        anchor = self.builder.pointer
        with self.scratch(2) as cells:
            constant, difference = cells
            self.builder.set_byte(constant, value)
            self.byte_difference(source, constant, difference)
            self.is_zero(difference, output)
        self.builder.move_to(anchor)

    def byte_add(
        self,
        left: int,
        right: int,
        carry: int,
        output: int,
    ) -> None:
        """Add bytes plus input carry; replace carry with the carry-out."""
        anchor = self.builder.pointer
        with self.scratch(4) as cells:
            left_copy, counter, zero, carry_input = cells
            self.copy_byte(left, left_copy)
            self.copy_byte(right, counter)
            self.copy_byte(carry, carry_input)
            self.builder.set_byte(carry, 0)
            self.builder.move_byte(left_copy, output)

            def note_wrap(control: int) -> None:
                self.is_zero(output, zero)

                def set_carry(program: BrainfuckBuilder) -> None:
                    program.set_byte(carry, 1)

                self.builder.if_nonzero_once(zero, set_carry)
                self.builder.move_to(control)

            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.builder.move_to(output)
            self.builder.emit("+")
            self.builder.move_to(counter)
            note_wrap(counter)
            self.builder.move_to(counter)
            self.builder.emit("]")

            def add_input_carry(program: BrainfuckBuilder) -> None:
                program.move_to(output)
                program.emit("+")
                program.move_to(carry_input)
                note_wrap(carry_input)

            self.builder.if_nonzero_once(carry_input, add_input_carry)
            self.builder.move_to(anchor)

    def word_add(
        self,
        left: Word,
        right: Word,
        output: Word,
        carry_out: int | None = None,
    ) -> None:
        if not (len(left) == len(right) == len(output)):
            raise ValueError("word add width mismatch")
        anchor = self.builder.pointer
        with self.scratch() as carry_cell:
            carry = carry_cell[0]
            self.builder.set_byte(carry, 0)
            for a, b, result in zip(left, right, output, strict=True):
                self.byte_add(a, b, carry, result)
            if carry_out is not None:
                self.copy_byte(carry, carry_out)
        self.builder.move_to(anchor)

    def byte_sub(
        self,
        left: int,
        right: int,
        borrow: int,
        output: int,
    ) -> None:
        """Subtract bytes plus borrow; replace borrow with borrow-out."""
        anchor = self.builder.pointer
        with self.scratch(4) as cells:
            left_copy, counter, wrapped, borrow_input = cells
            self.copy_byte(left, left_copy)
            self.copy_byte(right, counter)
            self.copy_byte(borrow, borrow_input)
            self.builder.set_byte(borrow, 0)
            self.builder.move_byte(left_copy, output)

            def note_wrap(control: int) -> None:
                self.builder.move_to(output)
                self.builder.emit("+")
                self.builder.move_to(control)
                self.is_zero(output, wrapped)
                self.builder.move_to(output)
                self.builder.emit("-")
                self.builder.move_to(control)

                def set_borrow(program: BrainfuckBuilder) -> None:
                    program.set_byte(borrow, 1)

                self.builder.if_nonzero_once(wrapped, set_borrow)
                self.builder.move_to(control)

            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.builder.move_to(output)
            self.builder.emit("-")
            self.builder.move_to(counter)
            note_wrap(counter)
            self.builder.move_to(counter)
            self.builder.emit("]")

            def subtract_input_borrow(program: BrainfuckBuilder) -> None:
                program.move_to(output)
                program.emit("-")
                program.move_to(borrow_input)
                note_wrap(borrow_input)

            self.builder.if_nonzero_once(borrow_input, subtract_input_borrow)
            self.builder.move_to(anchor)

    def word_sub_borrow(
        self,
        left: Word,
        right: Word,
        output: Word,
        borrow_out: int | None = None,
    ) -> None:
        if not (len(left) == len(right) == len(output)):
            raise ValueError("word subtract width mismatch")
        anchor = self.builder.pointer
        with self.scratch() as borrow_cell:
            borrow = borrow_cell[0]
            self.builder.set_byte(borrow, 0)
            for a, b, result in zip(left, right, output, strict=True):
                self.byte_sub(a, b, borrow, result)
            if borrow_out is not None:
                self.copy_byte(borrow, borrow_out)
        self.builder.move_to(anchor)

    def word_sub(self, left: Word, right: Word, output: Word) -> None:
        self.word_sub_borrow(left, right, output)

    def byte_complement(self, source: int, output: int) -> None:
        anchor = self.builder.pointer
        with self.scratch() as counter_cell:
            counter = counter_cell[0]
            self.copy_byte(source, counter)
            self.builder.set_byte(output, 255)
            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.builder.move_to(output)
            self.builder.emit("-")
            self.builder.move_to(counter)
            self.builder.emit("]")
            self.builder.move_to(anchor)

    def increment_word(self, word: Word) -> None:
        anchor = self.builder.pointer
        with self.scratch(2) as cells:
            carry, active = cells
            self.builder.set_byte(carry, 1)
            for byte in word:
                self.builder.move_byte(carry, active)

                def increment(program: BrainfuckBuilder, target: int = byte) -> None:
                    program.move_to(target)
                    program.emit("+")
                    program.move_to(active)
                    with self.scratch() as zero:
                        self.is_zero(target, zero[0])

                        def propagate(inner: BrainfuckBuilder) -> None:
                            inner.set_byte(carry, 1)

                        program.if_nonzero_once(zero[0], propagate)

                self.builder.if_nonzero_once(active, increment)
            self.builder.move_to(anchor)

    def word_negate(self, source: Word, output: Word) -> None:
        if len(source) != len(output):
            raise ValueError("word negate width mismatch")
        anchor = self.builder.pointer
        for left, result in zip(source, output, strict=True):
            self.byte_complement(left, result)
        self.increment_word(output)
        self.builder.move_to(anchor)

    def word_equal(self, left: Word, right: Word, output: int) -> None:
        if len(left) != len(right):
            raise ValueError("word equality width mismatch")
        anchor = self.builder.pointer
        with self.scratch(2) as cells:
            difference, mismatch = cells
            self.builder.set_byte(output, 1)
            for a, b in zip(left, right, strict=True):
                self.byte_difference(a, b, difference)
                self.nonzero(difference, mismatch)

                def reject(program: BrainfuckBuilder) -> None:
                    program.set_byte(output, 0)

                self.builder.if_nonzero_once(mismatch, reject)
        self.builder.move_to(anchor)

    def unsigned_less(self, left: Word, right: Word, output: int) -> None:
        if len(left) != len(right):
            raise ValueError("unsigned comparison width mismatch")
        anchor = self.builder.pointer
        with self.scratch(len(left) + 1) as cells:
            difference = cells[:-1]
            borrow = cells[-1]
            self.word_sub_borrow(left, right, difference, borrow)
            self.copy_byte(borrow, output)
        self.builder.move_to(anchor)

    def half_byte(self, source: int, quotient: int, remainder: int) -> None:
        """Unsigned divide by two, preserving source."""
        anchor = self.builder.pointer
        with self.scratch(2) as cells:
            counter, has_second = cells
            self.copy_byte(source, counter)
            self.builder.set_byte(quotient, 0)
            self.builder.set_byte(remainder, 0)
            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.builder.set_byte(remainder, 1)
            self.nonzero(counter, has_second)

            def consume_pair(program: BrainfuckBuilder) -> None:
                program.move_to(counter)
                program.emit("-")
                program.move_to(quotient)
                program.emit("+")
                program.move_to(has_second)
                program.set_byte(remainder, 0)

            self.builder.if_nonzero_once(has_second, consume_pair)
            self.builder.move_to(counter)
            self.builder.emit("]")
            self.builder.move_to(anchor)

    def sign_bit(self, word: Word, output: int) -> None:
        if not word:
            raise ValueError("empty word")
        anchor = self.builder.pointer
        with self.scratch(3) as cells:
            current, following, remainder = cells
            self.copy_byte(word[-1], current)
            for _ in range(7):
                self.half_byte(current, following, remainder)
                self.builder.move_byte(following, current)
            self.copy_byte(current, output)
        self.builder.move_to(anchor)

    def signed_less(self, left: Word, right: Word, output: int) -> None:
        if len(left) != len(right):
            raise ValueError("signed comparison width mismatch")
        anchor = self.builder.pointer
        with self.scratch(4) as cells:
            sign_left, sign_right, sign_difference, signs_differ = cells
            self.sign_bit(left, sign_left)
            self.sign_bit(right, sign_right)
            self.unsigned_less(left, right, output)
            self.byte_difference(sign_left, sign_right, sign_difference)
            self.nonzero(sign_difference, signs_differ)

            def choose_sign(program: BrainfuckBuilder) -> None:
                self.copy_byte(sign_left, output)

            self.builder.if_nonzero_once(signs_differ, choose_sign)
        self.builder.move_to(anchor)

    def shift_right_one(
        self,
        source: Word,
        output: Word,
        *,
        arithmetic: bool,
        shifted_out: int | None = None,
    ) -> None:
        if len(source) != len(output):
            raise ValueError("right shift width mismatch")
        anchor = self.builder.pointer
        with self.scratch(4) as cells:
            carry, quotient, remainder, active = cells
            if arithmetic:
                self.sign_bit(source, carry)
            else:
                self.builder.set_byte(carry, 0)
            for left, result in zip(reversed(source), reversed(output), strict=True):
                self.half_byte(left, quotient, remainder)
                self.copy_byte(quotient, result)
                self.nonzero(carry, active)

                def insert_high_bit(program: BrainfuckBuilder, target: int = result) -> None:
                    program.move_to(target)
                    program.emit("+" * 128)
                    program.move_to(active)

                self.builder.if_nonzero_once(active, insert_high_bit)
                self.builder.move_byte(remainder, carry)
            if shifted_out is not None:
                self.copy_byte(carry, shifted_out)
        self.builder.move_to(anchor)

    def shift_left_one(
        self,
        source: Word,
        output: Word,
        *,
        shifted_out: int | None = None,
    ) -> None:
        self.word_add(source, source, output, shifted_out)

    def shift_left(self, source: Word, count: int, output: Word) -> None:
        if len(source) != len(output):
            raise ValueError("left shift width mismatch")
        anchor = self.builder.pointer
        with self.scratch() as counter_cell:
            counter = counter_cell[0]
            self.copy_word(source, output)
            self.copy_byte(count, counter)
            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.shift_left_one(output, output)
            self.builder.move_to(counter)
            self.builder.emit("]")
            self.builder.move_to(anchor)

    def shift_right(
        self,
        source: Word,
        count: int,
        output: Word,
        *,
        arithmetic: bool,
    ) -> None:
        if len(source) != len(output):
            raise ValueError("right shift width mismatch")
        anchor = self.builder.pointer
        with self.scratch() as counter_cell:
            counter = counter_cell[0]
            self.copy_word(source, output)
            self.copy_byte(count, counter)
            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.shift_right_one(output, output, arithmetic=arithmetic)
            self.builder.move_to(counter)
            self.builder.emit("]")
            self.builder.move_to(anchor)

    def clz(self, source: Word, output: int) -> None:
        """Count leading zero bits; the result fits one byte."""
        anchor = self.builder.pointer
        with self.scratch(len(source) + 3) as cells:
            work = cells[: len(source)]
            loop_flag, nonzero_byte, bit_length = cells[-3:]
            self.copy_word(source, work)
            self.builder.set_byte(bit_length, 0)

            def refresh_flag() -> None:
                self.builder.set_byte(loop_flag, 0)
                for byte in work:
                    self.nonzero(byte, nonzero_byte)

                    def mark(program: BrainfuckBuilder) -> None:
                        program.set_byte(loop_flag, 1)

                    self.builder.if_nonzero_once(nonzero_byte, mark)

            refresh_flag()
            self.builder.move_to(loop_flag)
            self.builder.emit("[")
            self.builder.clear_here()
            self.shift_right_one(work, work, arithmetic=False)
            self.builder.move_to(bit_length)
            self.builder.emit("+")
            self.builder.move_to(loop_flag)
            refresh_flag()
            self.builder.move_to(loop_flag)
            self.builder.emit("]")
            self.builder.set_byte(output, len(source) * 8)
            self.builder.move_to(bit_length)
            self.builder.emit("[")
            self.builder.emit("-")
            self.builder.move_to(output)
            self.builder.emit("-")
            self.builder.move_to(bit_length)
            self.builder.emit("]")
            self.builder.move_to(anchor)

    def byte_xor(self, left: int, right: int, output: int) -> None:
        anchor = self.builder.pointer
        with self.scratch(8) as cells:
            left_work, right_work, lq, lr, rq, rr, bit_sum, is_one = cells
            self.copy_byte(left, left_work)
            self.copy_byte(right, right_work)
            self.builder.set_byte(output, 0)
            for bit in range(8):
                self.half_byte(left_work, lq, lr)
                self.builder.move_byte(lq, left_work)
                self.half_byte(right_work, rq, rr)
                self.builder.move_byte(rq, right_work)
                self.builder.set_byte(bit_sum, 0)
                self.copy_add_byte(lr, bit_sum)
                self.copy_add_byte(rr, bit_sum)
                self.byte_equal_constant(bit_sum, 1, is_one)

                def set_bit(program: BrainfuckBuilder, value: int = 1 << bit) -> None:
                    program.move_to(output)
                    program.emit("+" * value)
                    program.move_to(is_one)

                self.builder.if_nonzero_once(is_one, set_bit)
            self.builder.move_to(anchor)

    def word_xor(self, left: Word, right: Word, output: Word) -> None:
        if not (len(left) == len(right) == len(output)):
            raise ValueError("word xor width mismatch")
        anchor = self.builder.pointer
        for a, b, result in zip(left, right, output, strict=True):
            self.byte_xor(a, b, result)
        self.builder.move_to(anchor)

    def boolean_xor(self, left: int, right: int, output: int) -> None:
        anchor = self.builder.pointer
        with self.scratch() as difference:
            self.byte_difference(left, right, difference[0])
            self.nonzero(difference[0], output)
        self.builder.move_to(anchor)

    def word_abs(self, source: Word, magnitude: Word, sign: int) -> None:
        if len(source) != len(magnitude):
            raise ValueError("absolute-value width mismatch")
        anchor = self.builder.pointer
        with self.scratch() as active:
            self.sign_bit(source, sign)
            self.copy_word(source, magnitude)
            self.nonzero(sign, active[0])

            def negate(program: BrainfuckBuilder) -> None:
                self.word_negate(magnitude, magnitude)

            self.builder.if_nonzero_once(active[0], negate)
        self.builder.move_to(anchor)

    def unsigned_multiply(
        self,
        left: Word,
        right: Word,
        output: Word,
    ) -> None:
        if len(output) != len(left) + len(right):
            raise ValueError("full unsigned product width mismatch")
        anchor = self.builder.pointer
        with self.scratch(len(output) + len(right) + 3) as cells:
            split = len(output)
            multiplicand = cells[:split]
            multiplier = cells[split : split + len(right)]
            bit, active, counter = cells[-3:]
            self.clear_word(multiplicand)
            self.copy_word(left, multiplicand[: len(left)])
            self.copy_word(right, multiplier)
            self.clear_word(output)
            self.builder.set_byte(counter, len(right) * 8)
            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.shift_right_one(
                multiplier, multiplier, arithmetic=False, shifted_out=bit
            )
            self.nonzero(bit, active)

            def add_multiplicand(program: BrainfuckBuilder) -> None:
                self.word_add(output, multiplicand, output)

            self.builder.if_nonzero_once(active, add_multiplicand)
            self.shift_left_one(multiplicand, multiplicand)
            self.builder.move_to(counter)
            self.builder.emit("]")
            self.builder.move_to(anchor)

    def signed_multiply(self, left: Word, right: Word, output: Word) -> None:
        if len(output) != len(left) + len(right):
            raise ValueError("full signed product width mismatch")
        anchor = self.builder.pointer
        with self.scratch(
            len(left) + len(right) + len(output) + 4
        ) as cells:
            cursor = 0
            left_mag = cells[cursor : cursor + len(left)]
            cursor += len(left)
            right_mag = cells[cursor : cursor + len(right)]
            cursor += len(right)
            product = cells[cursor : cursor + len(output)]
            cursor += len(output)
            left_sign, right_sign, negative, active = cells[cursor : cursor + 4]
            self.word_abs(left, left_mag, left_sign)
            self.word_abs(right, right_mag, right_sign)
            self.unsigned_multiply(left_mag, right_mag, product)
            self.boolean_xor(left_sign, right_sign, negative)
            self.nonzero(negative, active)

            def negate(program: BrainfuckBuilder) -> None:
                self.word_negate(product, product)

            self.builder.if_nonzero_once(active, negate)
            self.copy_word(product, output)
        self.builder.move_to(anchor)

    def fp_mul(self, left: Word, right: Word, output: Word) -> None:
        if len(left) != 8 or len(right) != 8 or len(output) != 8:
            raise ValueError("fp_mul requires three 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(16) as product:
            self.signed_multiply(left, right, product)
            self.copy_word(product[6:14], output)
        self.builder.move_to(anchor)

    def packed_mul(self, activation: Word, code: Word, output: Word) -> None:
        if len(activation) != 8 or len(code) != 2 or len(output) != 8:
            raise ValueError("packed_mul requires 64 x 16 -> 64 bits")
        anchor = self.builder.pointer
        with self.scratch(19) as cells:
            product = cells[:10]
            shifted = cells[10:]
            self.signed_multiply(activation, code, product)
            self.copy_word(product[1:10], shifted)
            for _ in range(4):
                self.shift_right_one(shifted, shifted, arithmetic=True)
            self.copy_word(shifted[:8], output)
        self.builder.move_to(anchor)

    def expand_f12(self, code: Word, output: Word) -> None:
        """Sign-extend an int16 F12 code and shift it left by 36 bits."""
        if len(code) != 2 or len(output) != 8:
            raise ValueError("expand_f12 requires a 16-bit code and 64-bit output")
        if set(code) & set(output):
            raise ValueError("expand_f12 input and output must not overlap")
        anchor = self.builder.pointer
        with self.scratch(8) as cells:
            low, high, quotient, remainder, shifted_high, sign, active, spare = cells
            self.clear_word(output)
            self.copy_byte(code[0], low)
            self.copy_byte(low, output[4])
            for _ in range(4):
                self.shift_left_one([output[4]], [output[4]])
                self.half_byte(low, quotient, remainder)
                self.builder.move_byte(quotient, low)
            self.copy_byte(code[1], high)
            self.copy_byte(high, shifted_high)
            for _ in range(4):
                self.shift_left_one([shifted_high], [shifted_high])
                self.half_byte(high, quotient, remainder)
                self.builder.move_byte(quotient, high)
            self.word_add([low], [shifted_high], [output[5]])
            self.copy_byte(high, output[6])
            self.sign_bit(code, sign)
            self.nonzero(sign, active)

            def extend_negative(program: BrainfuckBuilder) -> None:
                program.move_to(output[6])
                program.emit("-" * 16)
                program.move_to(output[7])
                program.emit("-")
                program.move_to(active)

            self.builder.if_nonzero_once(active, extend_negative)
            self.builder.set_byte(spare, 0)
        self.builder.move_to(anchor)

    def xorshift64(self, source: Word, output: Word) -> None:
        if len(source) != 8 or len(output) != 8:
            raise ValueError("xorshift64 requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(16) as cells:
            state = cells[:8]
            shifted = cells[8:]
            self.copy_word(source, state)
            self.copy_word(state, shifted)
            for _ in range(13):
                self.shift_left_one(shifted, shifted)
            self.word_xor(state, shifted, state)
            self.copy_word(state, shifted)
            for _ in range(7):
                self.shift_right_one(shifted, shifted, arithmetic=False)
            self.word_xor(state, shifted, state)
            self.copy_word(state, shifted)
            for _ in range(17):
                self.shift_left_one(shifted, shifted)
            self.word_xor(state, shifted, state)
            self.copy_word(state, output)
        self.builder.move_to(anchor)

    def unsigned_divide(
        self,
        numerator: Word,
        denominator: Word,
        quotient_out: Word,
        remainder_out: Word | None = None,
    ) -> None:
        """Unsigned 64-bit restoring division with an optional remainder."""
        if not (
            len(numerator) == len(denominator) == len(quotient_out) == 8
        ):
            raise ValueError("unsigned_divide requires 64-bit words")
        if remainder_out is not None and len(remainder_out) != 8:
            raise ValueError("unsigned_divide remainder must be 64 bits")
        anchor = self.builder.pointer
        with self.scratch(8 + 9 + 9 + 8 + 9 + 7) as cells:
            cursor = 0
            stream = cells[cursor : cursor + 8]
            cursor += 8
            denominator_wide = cells[cursor : cursor + 9]
            cursor += 9
            remainder = cells[cursor : cursor + 9]
            cursor += 9
            quotient = cells[cursor : cursor + 8]
            cursor += 8
            difference = cells[cursor : cursor + 9]
            cursor += 9
            bit, active, less, greater_equal, counter, borrow, spare = cells[
                cursor : cursor + 7
            ]
            self.copy_word(numerator, stream)
            self.clear_word(denominator_wide)
            self.copy_word(denominator, denominator_wide[:8])
            self.clear_word(remainder)
            self.clear_word(quotient)
            self.builder.set_byte(counter, 64)
            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.shift_left_one(stream, stream, shifted_out=bit)
            self.shift_left_one(remainder, remainder)
            self.nonzero(bit, active)

            def append_bit(program: BrainfuckBuilder) -> None:
                program.move_to(remainder[0])
                program.emit("+")
                program.move_to(active)

            self.builder.if_nonzero_once(active, append_bit)
            self.shift_left_one(quotient, quotient)
            self.unsigned_less(remainder, denominator_wide, less)
            self.is_zero(less, greater_equal)

            def subtract(program: BrainfuckBuilder) -> None:
                self.word_sub_borrow(
                    remainder, denominator_wide, difference, borrow
                )
                self.copy_word(difference, remainder)
                program.move_to(quotient[0])
                program.emit("+")
                program.move_to(greater_equal)

            self.builder.if_nonzero_once(greater_equal, subtract)
            self.builder.move_to(counter)
            self.builder.emit("]")
            self.copy_word(quotient, quotient_out)
            if remainder_out is not None:
                self.copy_word(remainder[:8], remainder_out)
            self.builder.set_byte(spare, 0)
        self.builder.move_to(anchor)

    def signed_integer_divide(
        self,
        numerator: Word,
        denominator: Word,
        output: Word,
    ) -> None:
        """Signed int64 division with the oracle's truncation toward zero."""
        if not (
            len(numerator) == len(denominator) == len(output) == 8
        ):
            raise ValueError("signed integer divide requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(8 * 2 + 2) as cells:
            magnitude = cells[:8]
            quotient = cells[8:16]
            sign, active = cells[16:18]
            self.word_abs(numerator, magnitude, sign)
            self.unsigned_divide(magnitude, denominator, quotient)
            self.copy_word(quotient, output)
            self.nonzero(sign, active)

            def restore_sign(program: BrainfuckBuilder) -> None:
                self.word_negate(output, output)

            self.builder.if_nonzero_once(active, restore_sign)
        self.builder.move_to(anchor)

    def fp_atan_taylor(
        self,
        source: Word,
        max_terms: int,
        output: Word,
    ) -> None:
        """Match the oracle's fixed-point arctangent Taylor loop."""
        if len(source) != 8 or len(output) != 8:
            raise ValueError("atan Taylor requires 64-bit words")
        if not 1 <= max_terms <= 255:
            raise ValueError("atan Taylor term count must fit in one byte")
        anchor = self.builder.pointer
        with self.scratch(8 * 7 + 3) as cells:
            cursor = 0

            def word8() -> list[int]:
                nonlocal cursor
                result = cells[cursor : cursor + 8]
                cursor += 8
                return result

            square = word8()
            term = word8()
            total = word8()
            product = word8()
            denominator = word8()
            contribution = word8()
            two = word8()
            counter, run, active = cells[cursor : cursor + 3]

            self.fp_mul(source, source, square)
            self.copy_word(source, term)
            self.copy_word(source, total)
            self.set_word(denominator, 3)
            self.set_word(two, 2)
            self.builder.set_byte(counter, max_terms)
            self.builder.set_byte(run, 1)
            self.builder.move_to(run)
            self.builder.emit("[")
            self.builder.clear_here()
            self.fp_mul(term, square, product)
            self.word_negate(product, term)
            self.signed_integer_divide(
                term, denominator, contribution
            )
            self.word_nonzero(contribution, active)

            def accumulate(program: BrainfuckBuilder) -> None:
                self.word_add(total, contribution, total)
                self.word_add(denominator, two, denominator)
                program.move_to(counter)
                program.emit("-")
                self.nonzero(counter, run)
                program.move_to(active)

            self.builder.if_nonzero_once(active, accumulate)
            self.builder.move_to(run)
            self.builder.emit("]")
            self.copy_word(total, output)
        self.builder.move_to(anchor)

    def fp_compute_pi(self, output: Word) -> None:
        """Compute Q16.48 π with the oracle's exact Machin formula."""
        if len(output) != 8:
            raise ValueError("Machin pi output must be a 64-bit word")
        anchor = self.builder.pointer
        with self.scratch(8 * 6) as cells:
            x5 = cells[:8]
            atan5 = cells[8:16]
            x239 = cells[16:24]
            atan239 = cells[24:32]
            left = cells[32:40]
            right = cells[40:48]
            self.set_word(x5, FP_ONE_RAW // 5)
            self.fp_atan_taylor(x5, 40, atan5)
            self.set_word(x239, FP_ONE_RAW // 239)
            self.fp_atan_taylor(x239, 15, atan239)
            self.copy_word(atan5, left)
            self.copy_word(atan239, right)
            for _ in range(4):
                self.shift_left_one(left, left)
            for _ in range(2):
                self.shift_left_one(right, right)
            self.word_sub(left, right, output)
        self.builder.move_to(anchor)

    def unsigned_remainder_byte(
        self,
        numerator: Word,
        denominator: int,
        remainder_out: int,
    ) -> None:
        """Return a 64-bit unsigned word modulo one nonzero byte."""
        if len(numerator) != 8:
            raise ValueError("unsigned_remainder_byte requires a 64-bit word")
        anchor = self.builder.pointer
        with self.scratch(24) as cells:
            denominator_word = cells[:8]
            quotient = cells[8:16]
            remainder = cells[16:24]
            self.clear_word(denominator_word)
            self.copy_byte(denominator, denominator_word[0])
            self.unsigned_divide(
                numerator, denominator_word, quotient, remainder
            )
            self.copy_byte(remainder[0], remainder_out)
        self.builder.move_to(anchor)

    def unsigned_remainder_u16(
        self,
        numerator: Word,
        denominator: Word,
        remainder_out: Word,
    ) -> None:
        """Return an unsigned 64-bit numerator modulo a nonzero u16."""
        if len(numerator) != 8:
            raise ValueError("unsigned_remainder_u16 numerator must be 64 bits")
        if len(denominator) != 2 or len(remainder_out) != 2:
            raise ValueError("unsigned_remainder_u16 requires u16 words")
        anchor = self.builder.pointer
        with self.scratch(8 + 3 + 3 + 3 + 6) as cells:
            cursor = 0
            stream = cells[cursor : cursor + 8]
            cursor += 8
            denominator_wide = cells[cursor : cursor + 3]
            cursor += 3
            remainder = cells[cursor : cursor + 3]
            cursor += 3
            difference = cells[cursor : cursor + 3]
            cursor += 3
            bit, active, less, greater_equal, counter, borrow = cells[
                cursor : cursor + 6
            ]
            self.copy_word(numerator, stream)
            self.clear_word(denominator_wide)
            self.copy_word(denominator, denominator_wide[:2])
            self.clear_word(remainder)
            self.builder.set_byte(counter, 64)
            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.shift_left_one(stream, stream, shifted_out=bit)
            self.shift_left_one(remainder, remainder)
            self.nonzero(bit, active)

            def append_bit(program: BrainfuckBuilder) -> None:
                program.move_to(remainder[0])
                program.emit("+")
                program.move_to(active)

            self.builder.if_nonzero_once(active, append_bit)
            self.unsigned_less(remainder, denominator_wide, less)
            self.is_zero(less, greater_equal)

            def subtract(program: BrainfuckBuilder) -> None:
                self.word_sub_borrow(
                    remainder, denominator_wide, difference, borrow
                )
                self.copy_word(difference, remainder)
                program.move_to(greater_equal)

            self.builder.if_nonzero_once(greater_equal, subtract)
            self.builder.move_to(counter)
            self.builder.emit("]")
            self.copy_word(remainder[:2], remainder_out)
        self.builder.move_to(anchor)

    def fp_sqrt_fast(self, source: Word, output: Word) -> None:
        """Match the oracle's five-iteration 64-bit Adam square root."""
        if len(source) != 8 or len(output) != 8:
            raise ValueError("fp_sqrt_fast requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(8 * 7 + 13) as cells:
            cursor = 0

            def word8() -> list[int]:
                nonlocal cursor
                result = cells[cursor : cursor + 8]
                cursor += 8
                return result

            zero = word8()
            value = word8()
            root = word8()
            quotient = word8()
            total = word8()
            following = word8()
            one = word8()
            (
                positive,
                active,
                leading_zeroes,
                width_constant,
                bit_width,
                shift_count,
                half_remainder,
                run,
                iteration,
                descends,
                shift_24,
                spare_a,
                spare_b,
            ) = cells[cursor : cursor + 13]
            self.clear_word(zero)
            self.clear_word(output)
            self.signed_less(zero, source, positive)
            self.nonzero(positive, active)

            def calculate(program: BrainfuckBuilder) -> None:
                self.copy_word(source, value)
                self.clz(value, leading_zeroes)
                program.set_byte(width_constant, 64)
                self.byte_difference(
                    width_constant, leading_zeroes, bit_width
                )
                program.move_to(bit_width)
                program.emit("+")
                program.move_to(active)
                self.half_byte(bit_width, shift_count, half_remainder)
                self.set_word(one, 1)
                self.shift_left(one, shift_count, root)
                program.set_byte(run, 1)
                for _ in range(5):
                    program.move_byte(run, iteration)

                    def newton_step(inner: BrainfuckBuilder) -> None:
                        self.unsigned_divide(value, root, quotient)
                        self.word_add(root, quotient, total)
                        self.shift_right_one(
                            total, following, arithmetic=False
                        )
                        self.unsigned_less(following, root, descends)
                        self.nonzero(descends, spare_a)

                        def accept(branch: BrainfuckBuilder) -> None:
                            self.copy_word(following, root)
                            branch.set_byte(run, 1)

                        inner.if_nonzero_once(spare_a, accept)

                    program.if_nonzero_once(iteration, newton_step)
                program.set_byte(shift_24, 24)
                self.shift_left(root, shift_24, output)
                program.set_byte(spare_b, 0)
                program.move_to(active)

            self.builder.if_nonzero_once(active, calculate)
        self.builder.move_to(anchor)

    def fp_div(self, numerator: Word, denominator: Word, output: Word) -> None:
        if len(numerator) != 8 or len(denominator) != 8 or len(output) != 8:
            raise ValueError("fp_div requires three 64-bit words")
        anchor = self.builder.pointer
        # 8+8 magnitudes, 14-bitstream numerator, 15-byte denominator and
        # remainder, 14-byte quotient and temporary, plus control cells.
        with self.scratch(8 + 8 + 14 + 15 + 15 + 14 + 15 + 11) as cells:
            cursor = 0
            num_mag = cells[cursor : cursor + 8]; cursor += 8
            den_mag = cells[cursor : cursor + 8]; cursor += 8
            stream = cells[cursor : cursor + 14]; cursor += 14
            den_wide = cells[cursor : cursor + 15]; cursor += 15
            remainder = cells[cursor : cursor + 15]; cursor += 15
            quotient = cells[cursor : cursor + 14]; cursor += 14
            temporary = cells[cursor : cursor + 15]; cursor += 15
            (
                num_sign,
                den_sign,
                negative,
                bit,
                active,
                less,
                greater_equal,
                loop_counter,
                borrow,
                zero_den,
                nonzero_den,
            ) = cells[cursor : cursor + 11]
            self.word_abs(numerator, num_mag, num_sign)
            self.word_abs(denominator, den_mag, den_sign)
            self.clear_word(stream)
            self.copy_word(num_mag, stream[6:14])
            self.clear_word(den_wide)
            self.copy_word(den_mag, den_wide[:8])
            self.clear_word(remainder)
            self.clear_word(quotient)
            self.builder.set_byte(zero_den, 0)
            self.word_equal(den_mag, [zero_den] * 8, nonzero_den)
            # Valid inference never divides by zero; the equality above is
            # retained as a harness-visible guard cell, not a model value.
            self.builder.set_byte(loop_counter, 112)
            self.builder.move_to(loop_counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.shift_left_one(stream, stream, shifted_out=bit)
            self.shift_left_one(remainder, remainder)
            self.nonzero(bit, active)

            def append_bit(program: BrainfuckBuilder) -> None:
                program.move_to(remainder[0])
                program.emit("+")
                program.move_to(active)

            self.builder.if_nonzero_once(active, append_bit)
            self.shift_left_one(quotient, quotient)
            self.unsigned_less(remainder, den_wide, less)
            self.is_zero(less, greater_equal)

            def subtract(program: BrainfuckBuilder) -> None:
                self.word_sub_borrow(remainder, den_wide, temporary, borrow)
                self.copy_word(temporary, remainder)
                program.move_to(quotient[0])
                program.emit("+")
                program.move_to(greater_equal)

            self.builder.if_nonzero_once(greater_equal, subtract)
            self.builder.move_to(loop_counter)
            self.builder.emit("]")
            self.copy_word(quotient[:8], output)
            self.boolean_xor(num_sign, den_sign, negative)
            self.nonzero(negative, active)

            def restore_sign(program: BrainfuckBuilder) -> None:
                self.word_negate(output, output)

            self.builder.if_nonzero_once(active, restore_sign)
            self.builder.move_to(anchor)

    def fp_inv_sqrt(self, source: Word, output: Word) -> None:
        if len(source) != 8 or len(output) != 8:
            raise ValueError("fp_inv_sqrt requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(16 * 8 + 3 * 16 + 24) as cells:
            cursor = 0

            def word8() -> list[int]:
                nonlocal cursor
                result = cells[cursor : cursor + 8]
                cursor += 8
                return result

            zero = word8(); one = word8(); two = word8(); four = word8()
            xn = word8(); y = word8(); y2 = word8(); xy2 = word8()
            three = word8(); factor = word8(); temporary = word8()
            candidate = word8(); scaled = word8(); max64 = word8()
            spare_a = word8(); spare_b = word8()
            wide_y = cells[cursor : cursor + 16]; cursor += 16
            wide_scaled = cells[cursor : cursor + 16]; cursor += 16
            wide_max = cells[cursor : cursor + 16]; cursor += 16
            (
                positive,
                active,
                less,
                loop_flag,
                k_positive,
                k_negative,
                initial_one,
                run_newton,
                iteration,
                y_positive,
                fallback,
                scale_active,
                overflow,
                no_overflow,
                counter,
                flag_a,
                flag_b,
                flag_c,
                flag_d,
                flag_e,
                flag_f,
                flag_g,
                flag_h,
                flag_i,
            ) = cells[cursor : cursor + 24]
            self.clear_word(zero)
            self.set_word(one, 1 << 48)
            self.set_word(two, 2 << 48)
            self.set_word(four, 4 << 48)
            self.set_word(three, 3 << 48)
            self.set_word(max64, (1 << 63) - 1)
            self.signed_less(zero, source, positive)
            self.builder.set_byte(output[0], 0)
            self.clear_word(output)
            self.nonzero(positive, active)

            def calculate(program: BrainfuckBuilder) -> None:
                self.copy_word(source, xn)
                program.set_byte(k_positive, 0)
                program.set_byte(k_negative, 0)

                # Normalize values >= 4.0 by repeated exact shifts of two.
                self.unsigned_less(xn, four, less)
                self.is_zero(less, loop_flag)
                program.move_to(loop_flag)
                program.emit("[")
                program.clear_here()
                self.shift_right_one(xn, xn, arithmetic=False)
                self.shift_right_one(xn, xn, arithmetic=False)
                program.move_to(k_positive)
                program.emit("+")
                program.move_to(loop_flag)
                self.unsigned_less(xn, four, less)
                self.is_zero(less, loop_flag)
                program.move_to(loop_flag)
                program.emit("]")

                # Normalize values below 1.0 by repeated exact shifts of two.
                self.unsigned_less(xn, one, loop_flag)
                program.move_to(loop_flag)
                program.emit("[")
                program.clear_here()
                self.shift_left_one(xn, xn)
                self.shift_left_one(xn, xn)
                program.move_to(k_negative)
                program.emit("+")
                program.move_to(loop_flag)
                self.unsigned_less(xn, one, loop_flag)
                program.move_to(loop_flag)
                program.emit("]")

                # y0 is 1.0 on [1,2), otherwise 0.5 on [2,4).
                self.set_word(y, 1 << 47)
                self.unsigned_less(xn, two, initial_one)

                def choose_one(inner: BrainfuckBuilder) -> None:
                    self.set_word(y, 1 << 48)

                program.if_nonzero_once(initial_one, choose_one)
                program.set_byte(run_newton, 1)
                for _ in range(8):
                    program.move_byte(run_newton, iteration)

                    def newton_step(inner: BrainfuckBuilder) -> None:
                        self.fp_mul(y, y, y2)
                        self.fp_mul(xn, y2, xy2)
                        self.word_sub(three, xy2, factor)
                        # The C oracle shifts y*factor by 49 once.  fp_mul
                        # supplies the first arithmetic 48-bit shift and the
                        # next line supplies the final bit.  Range reduction
                        # bounds the intermediate to signed int64, so the two
                        # shifts are bit-identical to the oracle's wide shift.
                        self.fp_mul(y, factor, candidate)
                        self.shift_right_one(candidate, y, arithmetic=True)
                        self.signed_less(zero, y, y_positive)
                        inner.set_byte(fallback, 1)
                        self.nonzero(y_positive, flag_a)

                        def continue_iteration(branch: BrainfuckBuilder) -> None:
                            branch.set_byte(run_newton, 1)
                            branch.set_byte(fallback, 0)

                        inner.if_nonzero_once(flag_a, continue_iteration)

                        def force_one(branch: BrainfuckBuilder) -> None:
                            self.set_word(y, 1)

                        inner.if_nonzero_once(fallback, force_one)

                    program.if_nonzero_once(iteration, newton_step)

                self.copy_word(y, output)
                self.nonzero(k_positive, scale_active)

                def scale_down(inner: BrainfuckBuilder) -> None:
                    self.shift_right(
                        y, k_positive, output, arithmetic=False
                    )

                program.if_nonzero_once(scale_active, scale_down)
                self.nonzero(k_negative, scale_active)

                def scale_up(inner: BrainfuckBuilder) -> None:
                    self.clear_word(wide_y)
                    self.copy_word(y, wide_y[:8])
                    self.shift_left(wide_y, k_negative, wide_scaled)
                    self.clear_word(wide_max)
                    self.copy_word(max64, wide_max[:8])
                    self.unsigned_less(wide_max, wide_scaled, overflow)
                    self.copy_word(wide_scaled[:8], output)
                    self.is_zero(overflow, no_overflow)
                    self.nonzero(overflow, flag_b)

                    def saturate(branch: BrainfuckBuilder) -> None:
                        self.copy_word(max64, output)

                    inner.if_nonzero_once(flag_b, saturate)

                program.if_nonzero_once(scale_active, scale_up)
                program.move_to(active)

            self.builder.if_nonzero_once(active, calculate)
        self.builder.move_to(anchor)

    def fp_exp_dyadic(self, source: Word, output: Word) -> None:
        if len(source) != 8 or len(output) != 8:
            raise ValueError("fp_exp_dyadic requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(8 * 4 + 2) as cells:
            shifted = cells[:8]
            one = cells[8:16]
            base = cells[16:24]
            temporary = cells[24:32]
            shift_count, square_count = cells[32:34]
            self.set_word(one, 1 << 48)
            self.builder.set_byte(shift_count, 14)
            self.shift_right(
                source, shift_count, shifted, arithmetic=True
            )
            self.word_add(one, shifted, base)
            self.copy_word(base, output)
            self.builder.set_byte(square_count, 14)
            self.builder.move_to(square_count)
            self.builder.emit("[")
            self.builder.emit("-")
            self.fp_mul(output, output, temporary)
            self.copy_word(temporary, output)
            self.builder.move_to(square_count)
            self.builder.emit("]")
            self.builder.move_to(anchor)

    def fp_exp(self, source: Word, output: Word) -> None:
        if len(source) != 8 or len(output) != 8:
            raise ValueError("fp_exp requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(8 * 4 + 7) as cells:
            zero = cells[:8]
            magnitude = cells[8:16]
            positive_result = cells[16:24]
            one = cells[24:32]
            sign, negative_path, nonnegative_path, nonzero_result, active, flag, spare = cells[32:39]
            self.clear_word(zero)
            self.set_word(one, 1 << 48)
            self.sign_bit(source, sign)
            self.copy_word(source, magnitude)
            self.nonzero(sign, negative_path)
            self.is_zero(sign, nonnegative_path)

            def negate_input(program: BrainfuckBuilder) -> None:
                self.word_negate(magnitude, magnitude)

            self.builder.if_nonzero_once(negative_path, negate_input)
            self.fp_exp_dyadic(magnitude, positive_result)
            self.is_zero(sign, nonnegative_path)

            def copy_positive(program: BrainfuckBuilder) -> None:
                self.copy_word(positive_result, output)

            self.builder.if_nonzero_once(nonnegative_path, copy_positive)
            self.nonzero(sign, negative_path)

            def reciprocal(program: BrainfuckBuilder) -> None:
                self.word_equal(positive_result, zero, flag)
                self.is_zero(flag, nonzero_result)

                def divide(branch: BrainfuckBuilder) -> None:
                    self.fp_div(one, positive_result, output)

                program.if_nonzero_once(nonzero_result, divide)

                def return_zero(branch: BrainfuckBuilder) -> None:
                    self.clear_word(output)

                self.nonzero(flag, active)
                program.if_nonzero_once(active, return_zero)

            self.builder.if_nonzero_once(negative_path, reciprocal)
        self.builder.move_to(anchor)

    def fp_safe_exp(self, source: Word, output: Word) -> None:
        if len(source) != 8 or len(output) != 8:
            raise ValueError("fp_safe_exp requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(8 * 3 + 6) as cells:
            value = cells[:8]
            ten = cells[8:16]
            negative_ten = cells[16:24]
            above, below, run, active, spare_a, spare_b = cells[24:30]
            self.copy_word(source, value)
            self.set_word(ten, 10 << 48)
            self.word_negate(ten, negative_ten)
            self.signed_less(ten, value, above)
            self.nonzero(above, active)

            def clamp(program: BrainfuckBuilder) -> None:
                self.copy_word(ten, value)

            self.builder.if_nonzero_once(active, clamp)
            self.signed_less(value, negative_ten, below)
            self.is_zero(below, run)
            self.clear_word(output)
            self.nonzero(run, active)

            def calculate(program: BrainfuckBuilder) -> None:
                self.fp_exp(value, output)

            self.builder.if_nonzero_once(active, calculate)
        self.builder.move_to(anchor)

    def fp_safe_log(self, source: Word, output: Word) -> None:
        """Match the oracle's clamped ten-iteration logarithm."""
        if len(source) != 8 or len(output) != 8:
            raise ValueError("fp_safe_log requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(8 * 17 + 13) as cells:
            cursor = 0

            def word8() -> list[int]:
                nonlocal cursor
                result = cells[cursor : cursor + 8]
                cursor += 8
                return result

            zero = word8()
            value = word8()
            raw_four = word8()
            sentinel = word8()
            ln2 = word8()
            one = word8()
            fifteen = word8()
            leading_zeroes_q = word8()
            approximation = word8()
            y = word8()
            exponential = word8()
            ratio = word8()
            y_minus_one = word8()
            y_new = word8()
            difference = word8()
            magnitude = word8()
            two = word8()
            (
                positive,
                active,
                below_four,
                leading_zeroes,
                run,
                iteration,
                exponential_zero,
                exponential_nonzero,
                difference_sign,
                converged,
                continue_iteration,
                spare_a,
                spare_b,
            ) = cells[cursor : cursor + 13]
            self.clear_word(zero)
            self.set_word(sentinel, -(50 << 48))
            self.copy_word(sentinel, output)
            self.signed_less(zero, source, positive)
            self.nonzero(positive, active)

            def calculate(program: BrainfuckBuilder) -> None:
                self.copy_word(source, value)
                self.set_word(raw_four, 4)
                self.unsigned_less(value, raw_four, below_four)
                self.nonzero(below_four, spare_a)

                def clamp(branch: BrainfuckBuilder) -> None:
                    self.copy_word(raw_four, value)

                program.if_nonzero_once(spare_a, clamp)
                self.clz(value, leading_zeroes)
                self.clear_word(leading_zeroes_q)
                self.copy_byte(leading_zeroes, leading_zeroes_q[6])
                self.set_word(fifteen, 15 << 48)
                self.word_sub(
                    fifteen, leading_zeroes_q, approximation
                )
                self.set_word(ln2, FP_LN2_RAW)
                self.fp_mul(approximation, ln2, y)
                self.set_word(one, FP_ONE_RAW)
                self.set_word(two, 2)
                program.set_byte(run, 1)
                for _ in range(10):
                    program.move_byte(run, iteration)

                    def newton_step(inner: BrainfuckBuilder) -> None:
                        self.fp_exp(y, exponential)
                        self.word_equal(
                            exponential, zero, exponential_zero
                        )
                        self.is_zero(
                            exponential_zero, exponential_nonzero
                        )
                        self.nonzero(exponential_nonzero, spare_b)

                        def refine(branch: BrainfuckBuilder) -> None:
                            self.fp_div(value, exponential, ratio)
                            self.word_sub(y, one, y_minus_one)
                            self.word_add(y_minus_one, ratio, y_new)
                            self.word_sub(y_new, y, difference)
                            self.word_abs(
                                difference, magnitude, difference_sign
                            )
                            self.unsigned_less(
                                magnitude, two, converged
                            )
                            self.is_zero(
                                converged, continue_iteration
                            )
                            self.nonzero(
                                continue_iteration, exponential_nonzero
                            )

                            def accept(next_branch: BrainfuckBuilder) -> None:
                                self.copy_word(y_new, y)
                                next_branch.set_byte(run, 1)

                            branch.if_nonzero_once(
                                exponential_nonzero, accept
                            )

                        inner.if_nonzero_once(spare_b, refine)

                    program.if_nonzero_once(iteration, newton_step)
                self.copy_word(y, output)
                program.move_to(active)

            self.builder.if_nonzero_once(active, calculate)
        self.builder.move_to(anchor)

    def fp_sincos(
        self,
        angle: Word,
        cosine_out: Word,
        sine_out: Word,
        pi_value: Word | None = None,
    ) -> None:
        """CORDIC sine/cosine using the oracle's pinned runtime constants."""
        if not (
            len(angle) == len(cosine_out) == len(sine_out) == 8
        ):
            raise ValueError("fp_sincos requires 64-bit words")
        if pi_value is not None and len(pi_value) != 8:
            raise ValueError("fp_sincos pi value must be a 64-bit word")
        anchor = self.builder.pointer
        with self.scratch(8 * 14 + 12) as cells:
            cursor = 0

            def word8() -> list[int]:
                nonlocal cursor
                result = cells[cursor : cursor + 8]
                cursor += 8
                return result

            z = word8()
            x = word8()
            y = word8()
            shifted_x = word8()
            shifted_y = word8()
            next_x = word8()
            next_y = word8()
            next_z = word8()
            pi = word8()
            negative_pi = word8()
            two_pi = word8()
            pi_half = word8()
            angle_constant = word8()
            zero = word8()
            (
                reduce_high,
                reduce_low,
                quadrant_high,
                quadrant_low,
                negate_cosine,
                shift_count,
                negative,
                nonnegative,
                active,
                spare_a,
                spare_b,
                spare_c,
            ) = cells[cursor : cursor + 12]
            self.copy_word(angle, z)
            self.clear_word(zero)
            if pi_value is None:
                self.set_word(pi, FP_PI_RAW)
            else:
                self.copy_word(pi_value, pi)
            self.word_negate(pi, negative_pi)
            self.shift_left_one(pi, two_pi)
            self.shift_right_one(pi, pi_half, arithmetic=True)
            self.signed_less(pi, z, reduce_high)
            self.builder.move_to(reduce_high)
            self.builder.emit("[")
            self.builder.clear_here()
            self.word_sub(z, two_pi, next_z)
            self.copy_word(next_z, z)
            self.builder.move_to(reduce_high)
            self.signed_less(pi, z, reduce_high)
            self.builder.move_to(reduce_high)
            self.builder.emit("]")
            self.signed_less(z, negative_pi, reduce_low)
            self.builder.move_to(reduce_low)
            self.builder.emit("[")
            self.builder.clear_here()
            self.word_add(z, two_pi, next_z)
            self.copy_word(next_z, z)
            self.builder.move_to(reduce_low)
            self.signed_less(z, negative_pi, reduce_low)
            self.builder.move_to(reduce_low)
            self.builder.emit("]")

            self.builder.set_byte(negate_cosine, 0)
            self.signed_less(pi_half, z, quadrant_high)
            self.nonzero(quadrant_high, active)

            def reflect_high(program: BrainfuckBuilder) -> None:
                self.word_sub(pi, z, next_z)
                self.copy_word(next_z, z)
                program.set_byte(negate_cosine, 1)

            self.builder.if_nonzero_once(active, reflect_high)
            self.word_negate(pi_half, next_z)
            self.signed_less(z, next_z, quadrant_low)
            self.nonzero(quadrant_low, active)

            def reflect_low(program: BrainfuckBuilder) -> None:
                self.word_sub(negative_pi, z, next_z)
                self.copy_word(next_z, z)
                program.set_byte(negate_cosine, 1)

            self.builder.if_nonzero_once(active, reflect_low)
            self.set_word(x, FP_CORDIC_GAIN_RAW)
            self.clear_word(y)

            for index, constant in enumerate(FP_CORDIC_ANGLES_RAW):
                self.builder.set_byte(shift_count, index)
                self.shift_right(
                    x, shift_count, shifted_x, arithmetic=True
                )
                self.shift_right(
                    y, shift_count, shifted_y, arithmetic=True
                )
                self.signed_less(z, zero, negative)
                self.is_zero(negative, nonnegative)
                self.nonzero(nonnegative, spare_a)
                if index == 0 and pi_value is not None:
                    self.shift_right_one(pi_half, angle_constant, arithmetic=True)
                else:
                    self.set_word(angle_constant, constant)

                def rotate_positive(program: BrainfuckBuilder) -> None:
                    self.word_sub(x, shifted_y, next_x)
                    self.word_add(y, shifted_x, next_y)
                    self.word_sub(z, angle_constant, next_z)

                self.builder.if_nonzero_once(spare_a, rotate_positive)
                self.nonzero(negative, spare_b)

                def rotate_negative(program: BrainfuckBuilder) -> None:
                    self.word_add(x, shifted_y, next_x)
                    self.word_sub(y, shifted_x, next_y)
                    self.word_add(z, angle_constant, next_z)

                self.builder.if_nonzero_once(spare_b, rotate_negative)
                self.copy_word(next_x, x)
                self.copy_word(next_y, y)
                self.copy_word(next_z, z)

            self.copy_word(x, cosine_out)
            self.copy_word(y, sine_out)
            self.nonzero(negate_cosine, active)

            def negate(program: BrainfuckBuilder) -> None:
                self.word_negate(cosine_out, cosine_out)

            self.builder.if_nonzero_once(active, negate)
            self.builder.set_byte(spare_c, 0)
        self.builder.move_to(anchor)

    def fnv1a_step(self, hash_word: Word, byte: int) -> None:
        if len(hash_word) != 8:
            raise ValueError("FNV-1a state must be 64 bits")
        anchor = self.builder.pointer
        with self.scratch(8 + 16) as cells:
            prime = cells[:8]
            product = cells[8:24]
            self.byte_xor(hash_word[0], byte, hash_word[0])
            self.set_word(prime, 1_099_511_628_211)
            self.unsigned_multiply(hash_word, prime, product)
            self.copy_word(product[:8], hash_word)
        self.builder.move_to(anchor)

    def rng_uniform(self, state: Word, output: Word) -> None:
        if len(state) != 8 or len(output) != 8:
            raise ValueError("rng_uniform requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(8) as following:
            self.xorshift64(state, following)
            self.copy_word(following, state)
            self.clear_word(output)
            self.copy_word(following[2:8], output[:6])
        self.builder.move_to(anchor)

    def fp_gaussian(
        self,
        state: Word,
        mean: Word,
        deviation: Word,
        output: Word,
    ) -> None:
        """Consume twelve uniforms and return the oracle's CLT Gaussian."""
        if not (
            len(state) == len(mean) == len(deviation) == len(output) == 8
        ):
            raise ValueError("fp_gaussian requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(8 * 5) as cells:
            total = cells[:8]
            uniform = cells[8:16]
            six = cells[16:24]
            centered = cells[24:32]
            scaled = cells[32:40]
            self.clear_word(total)
            for _ in range(12):
                self.rng_uniform(state, uniform)
                self.word_add(total, uniform, total)
            self.set_word(six, 6 << 48)
            self.word_sub(total, six, centered)
            self.fp_mul(deviation, centered, scaled)
            self.word_add(mean, scaled, output)
        self.builder.move_to(anchor)

    def select_indexed_byte(
        self,
        values: Word,
        index: int,
        output: int,
    ) -> None:
        """Select one byte from a compile-time-sized array by runtime index."""
        anchor = self.builder.pointer
        with self.scratch(2) as cells:
            match, active = cells
            self.builder.set_byte(output, 0)
            for position, value in enumerate(values):
                self.byte_equal_constant(index, position, match)
                self.nonzero(match, active)

                def select(
                    program: BrainfuckBuilder,
                    source: int = value,
                ) -> None:
                    self.copy_byte(source, output)

                self.builder.if_nonzero_once(active, select)
        self.builder.move_to(anchor)

    def store_indexed_byte(
        self,
        values: Word,
        index: int,
        source: int,
    ) -> None:
        """Store one byte into a compile-time-sized array by runtime index."""
        anchor = self.builder.pointer
        with self.scratch(2) as cells:
            match, active = cells
            for position, destination in enumerate(values):
                self.byte_equal_constant(index, position, match)
                self.nonzero(match, active)

                def store(
                    program: BrainfuckBuilder,
                    target: int = destination,
                ) -> None:
                    self.copy_byte(source, target)

                self.builder.if_nonzero_once(active, store)
        self.builder.move_to(anchor)

    def shuffle_bytes(
        self,
        state: Word,
        length: int,
        values: Word,
    ) -> None:
        """Initialize and Fisher-Yates shuffle a small byte array."""
        if len(state) != 8 or not 1 <= len(values) <= 255:
            raise ValueError("shuffle_bytes requires a 64-bit state and bytes")
        anchor = self.builder.pointer
        with self.scratch(8 + 10) as cells:
            following = cells[:8]
            (
                one,
                two,
                index,
                divisor,
                selected,
                value_at_index,
                value_at_selected,
                less_than_two,
                run,
                iteration,
            ) = cells[8:18]
            for position, cell in enumerate(values):
                self.builder.set_byte(cell, position)
            self.builder.set_byte(one, 1)
            self.builder.set_byte(two, 2)
            self.byte_difference(length, one, index)
            self.unsigned_less([length], [two], less_than_two)
            self.is_zero(less_than_two, run)
            self.builder.move_to(run)
            self.builder.emit("[")
            self.builder.clear_here()
            self.xorshift64(state, following)
            self.copy_word(following, state)
            self.copy_byte(index, divisor)
            self.builder.move_to(divisor)
            self.builder.emit("+")
            self.builder.move_to(run)
            self.unsigned_remainder_byte(state, divisor, selected)
            self.select_indexed_byte(values, index, value_at_index)
            self.select_indexed_byte(values, selected, value_at_selected)
            self.store_indexed_byte(values, index, value_at_selected)
            self.store_indexed_byte(values, selected, value_at_index)
            self.builder.move_to(index)
            self.builder.emit("-")
            self.builder.move_to(run)
            self.nonzero(index, iteration)
            self.copy_byte(iteration, run)
            self.builder.move_to(run)
            self.builder.emit("]")
        self.builder.move_to(anchor)

    def format_loss4(
        self,
        source: Word,
        length_out: int,
        text_out: Word,
    ) -> None:
        """Format signed Q16.48 with four digits and ties-to-even rounding."""
        if len(source) != 8 or len(text_out) < 11:
            raise ValueError("format_loss4 requires 64 bits and 11 text bytes")
        anchor = self.builder.pointer
        with self.scratch(8 + 8 + 16 + 8 + 6 + 6 + 8 + 8 + 20 + 4 + 12) as cells:
            cursor = 0
            magnitude = cells[cursor : cursor + 8]
            cursor += 8
            ten_thousand = cells[cursor : cursor + 8]
            cursor += 8
            product = cells[cursor : cursor + 16]
            cursor += 16
            scaled = cells[cursor : cursor + 8]
            cursor += 8
            remainder = cells[cursor : cursor + 6]
            cursor += 6
            half = cells[cursor : cursor + 6]
            cursor += 6
            work = cells[cursor : cursor + 8]
            cursor += 8
            quotient = cells[cursor : cursor + 8]
            cursor += 8
            integer_digits = cells[cursor : cursor + 20]
            cursor += 20
            fraction_digits = cells[cursor : cursor + 4]
            cursor += 4
            (
                sign,
                above_half,
                equal_half,
                half_quotient,
                odd,
                round_up,
                integer_length,
                digit,
                match,
                active,
                spare_a,
                spare_b,
            ) = cells[cursor : cursor + 12]
            self.word_abs(source, magnitude, sign)
            self.set_word(ten_thousand, 10_000)
            self.unsigned_multiply(magnitude, ten_thousand, product)
            self.copy_word(product[6:14], scaled)
            self.copy_word(product[:6], remainder)
            self.set_word(half, 1 << 47)
            self.unsigned_less(half, remainder, above_half)
            self.word_equal(half, remainder, equal_half)
            self.half_byte(scaled[0], half_quotient, odd)
            self.builder.set_byte(round_up, 0)
            self.nonzero(above_half, active)

            def mark_round_up(program: BrainfuckBuilder) -> None:
                program.set_byte(round_up, 1)

            self.builder.if_nonzero_once(active, mark_round_up)
            self.nonzero(equal_half, active)

            def inspect_tie(program: BrainfuckBuilder) -> None:
                self.nonzero(odd, spare_a)

                def mark_tie(inner: BrainfuckBuilder) -> None:
                    inner.set_byte(round_up, 1)

                program.if_nonzero_once(spare_a, mark_tie)

            self.builder.if_nonzero_once(active, inspect_tie)
            self.nonzero(round_up, active)

            def increment(program: BrainfuckBuilder) -> None:
                self.increment_word(scaled)

            self.builder.if_nonzero_once(active, increment)
            self.copy_word(scaled, work)
            for index in range(3, -1, -1):
                self.unsigned_divide_ten(work, quotient, digit)
                self.builder.set_byte(fraction_digits[index], ord("0"))
                self.copy_add_byte(digit, fraction_digits[index])
                self.copy_word(quotient, work)
            self.format_unsigned_decimal(
                work, integer_length, integer_digits
            )
            self.clear_word(text_out)
            self.copy_byte(integer_length, length_out)
            self.builder.move_to(length_out)
            self.builder.emit("+++++")
            self.builder.move_to(anchor)
            for width in range(1, 6):
                self.byte_equal_constant(integer_length, width, match)
                self.nonzero(match, active)

                def render(
                    program: BrainfuckBuilder,
                    digit_count: int = width,
                ) -> None:
                    for index in range(digit_count):
                        self.copy_byte(integer_digits[index], text_out[index])
                    program.set_byte(text_out[digit_count], ord("."))
                    for index in range(4):
                        self.copy_byte(
                            fraction_digits[index],
                            text_out[digit_count + 1 + index],
                        )

                self.builder.if_nonzero_once(active, render)
            self.nonzero(sign, active)

            def prepend_sign(program: BrainfuckBuilder) -> None:
                for index in range(len(text_out) - 1, 0, -1):
                    self.copy_byte(text_out[index - 1], text_out[index])
                program.set_byte(text_out[0], ord("-"))
                program.move_to(length_out)
                program.emit("+")
                program.move_to(active)

            self.builder.if_nonzero_once(active, prepend_sign)
            self.builder.set_byte(spare_b, 0)
        self.builder.move_to(anchor)

    def round_f12_export(
        self,
        source: Word,
        output: Word,
        saturated_out: int,
    ) -> None:
        """Round a signed Q16.48 word to F12, preserving signed endpoints."""
        if len(source) != 8 or len(output) != 8:
            raise ValueError("round_f12_export requires 64-bit words")
        anchor = self.builder.pointer
        with self.scratch(8 * 5 + 8) as cells:
            magnitude = cells[:8]
            half = cells[8:16]
            biased = cells[16:24]
            rounded = cells[24:32]
            maximum = cells[32:40]
            (
                sign,
                carry,
                positive,
                active,
                overflow,
                spare_a,
                spare_b,
                spare_c,
            ) = cells[40:48]
            self.word_abs(source, magnitude, sign)
            self.set_word(half, 1 << 35)
            self.word_add(magnitude, half, biased, carry)
            self.copy_word(biased, rounded)
            for byte in rounded[:4]:
                self.builder.set_byte(byte, 0)
            for _ in range(4):
                self.shift_right_one(
                    [rounded[4]], [rounded[4]], arithmetic=False
                )
            for _ in range(4):
                self.shift_left_one([rounded[4]], [rounded[4]])
            self.copy_word(rounded, output)
            self.builder.set_byte(saturated_out, 0)
            self.is_zero(sign, positive)
            self.nonzero(positive, active)

            def check_positive(program: BrainfuckBuilder) -> None:
                self.sign_bit(rounded, overflow)
                self.nonzero(overflow, spare_a)

                def saturate(branch: BrainfuckBuilder) -> None:
                    self.set_word(maximum, (1 << 63) - 1)
                    self.copy_word(maximum, output)
                    branch.set_byte(saturated_out, 1)

                program.if_nonzero_once(spare_a, saturate)

            self.builder.if_nonzero_once(active, check_positive)
            self.nonzero(sign, active)

            def restore_negative(program: BrainfuckBuilder) -> None:
                self.word_negate(rounded, output)

            self.builder.if_nonzero_once(active, restore_negative)
            self.builder.set_byte(spare_b, 0)
            self.builder.set_byte(spare_c, 0)
        self.builder.move_to(anchor)

    def unsigned_divide_ten(
        self,
        source: Word,
        quotient: Word,
        remainder_out: int,
    ) -> None:
        """Unsigned divide-by-ten used by decimal formatting."""
        if len(source) != len(quotient):
            raise ValueError("divide-by-ten width mismatch")
        anchor = self.builder.pointer
        with self.scratch(len(source) + 9) as cells:
            stream = cells[: len(source)]
            remainder, ten, bit, active, less, ge, difference, counter, old = cells[len(source) :]
            self.copy_word(source, stream)
            self.clear_word(quotient)
            self.builder.set_byte(remainder, 0)
            self.builder.set_byte(ten, 10)
            self.builder.set_byte(counter, len(source) * 8)
            self.builder.move_to(counter)
            self.builder.emit("[")
            self.builder.emit("-")
            self.shift_left_one(stream, stream, shifted_out=bit)
            self.shift_left_one(quotient, quotient)
            # remainder = remainder*2 + incoming_bit (range 0..19).
            self.copy_byte(remainder, old)
            self.builder.move_to(remainder)
            self.builder.clear_here()
            self.builder.move_to(counter)
            self.copy_add_byte(old, remainder)
            self.copy_add_byte(old, remainder)
            self.nonzero(bit, active)

            def append_bit(program: BrainfuckBuilder) -> None:
                program.move_to(remainder)
                program.emit("+")
                program.move_to(active)

            self.builder.if_nonzero_once(active, append_bit)
            self.unsigned_less([remainder], [ten], less)
            self.is_zero(less, ge)

            def subtract_ten(program: BrainfuckBuilder) -> None:
                self.byte_difference(remainder, ten, difference)
                self.copy_byte(difference, remainder)
                program.move_to(quotient[0])
                program.emit("+")
                program.move_to(ge)

            self.builder.if_nonzero_once(ge, subtract_ten)
            self.builder.move_to(counter)
            self.builder.emit("]")
            self.copy_byte(remainder, remainder_out)
            self.builder.move_to(anchor)

    def format_unsigned_decimal(
        self,
        source: Word,
        length_out: int,
        digits_out: Word,
    ) -> None:
        if len(digits_out) < 20:
            raise ValueError("decimal buffer must contain at least 20 bytes")
        anchor = self.builder.pointer
        with self.scratch(len(source) * 2 + 6) as cells:
            work = cells[: len(source)]
            quotient = cells[len(source) : 2 * len(source)]
            remainder, loop_flag, byte_nonzero, active, zero_flag, spare = cells[2 * len(source) :]
            self.copy_word(source, work)
            self.clear_word(digits_out)
            self.builder.set_byte(length_out, 0)

            def refresh() -> None:
                self.builder.set_byte(loop_flag, 0)
                for byte in work:
                    self.nonzero(byte, byte_nonzero)

                    def mark(program: BrainfuckBuilder) -> None:
                        program.set_byte(loop_flag, 1)

                    self.builder.if_nonzero_once(byte_nonzero, mark)

            refresh()
            self.is_zero(loop_flag, zero_flag)

            def render_zero(program: BrainfuckBuilder) -> None:
                program.set_byte(length_out, 1)
                program.set_byte(digits_out[0], ord("0"))

            self.builder.if_nonzero_once(zero_flag, render_zero)
            self.builder.move_to(loop_flag)
            self.builder.emit("[")
            self.builder.clear_here()
            self.unsigned_divide_ten(work, quotient, remainder)
            # Shift the existing ASCII prefix right and prepend the next
            # least-significant digit. Unused bytes remain zero.
            for index in range(len(digits_out) - 1, 0, -1):
                self.copy_byte(digits_out[index - 1], digits_out[index])
            self.builder.set_byte(digits_out[0], ord("0"))
            self.copy_add_byte(remainder, digits_out[0])
            self.builder.move_to(length_out)
            self.builder.emit("+")
            self.builder.move_to(loop_flag)
            self.copy_word(quotient, work)
            refresh()
            self.builder.move_to(loop_flag)
            self.builder.emit("]")
            self.builder.move_to(anchor)

    def nibble_ascii(self, nibble: int, output: int) -> None:
        anchor = self.builder.pointer
        with self.scratch(4) as cells:
            ten, less, greater_equal, active = cells
            self.builder.set_byte(output, ord("0"))
            self.copy_add_byte(nibble, output)
            self.builder.set_byte(ten, 10)
            self.unsigned_less([nibble], [ten], less)
            self.is_zero(less, greater_equal)
            self.nonzero(greater_equal, active)

            def add_alpha_offset(program: BrainfuckBuilder) -> None:
                program.move_to(output)
                program.emit("+" * (ord("a") - ord("0") - 10))
                program.move_to(active)

            self.builder.if_nonzero_once(active, add_alpha_offset)
        self.builder.move_to(anchor)

    def format_hex16(self, source: Word, output: Word) -> None:
        if len(source) != 8 or len(output) != 16:
            raise ValueError("hex formatter requires 64 bits and 16 bytes")
        anchor = self.builder.pointer
        with self.scratch(6) as cells:
            current, following, remainder, high, high_times_16, counter = cells
            output_index = 0
            for byte in reversed(source):
                self.copy_byte(byte, current)
                for _ in range(4):
                    self.half_byte(current, following, remainder)
                    self.builder.move_byte(following, current)
                self.copy_byte(current, high)
                self.builder.set_byte(high_times_16, 0)
                self.copy_byte(high, counter)
                self.builder.move_to(counter)
                self.builder.emit("[")
                self.builder.emit("-")
                self.builder.move_to(high_times_16)
                self.builder.emit("+" * 16)
                self.builder.move_to(counter)
                self.builder.emit("]")
                self.byte_difference(byte, high_times_16, remainder)
                self.nibble_ascii(high, output[output_index])
                self.nibble_ascii(remainder, output[output_index + 1])
                output_index += 2
            self.builder.move_to(anchor)
