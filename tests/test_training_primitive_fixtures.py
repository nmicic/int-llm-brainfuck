#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić

from __future__ import annotations

import hashlib
import struct
import unittest
from pathlib import Path

from tools import mgw_precision


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "reference/training"
MASK64 = (1 << 64) - 1
FP_ONE = 1 << 48


def xorshift(value: int) -> int:
    value ^= value << 13 & MASK64
    value ^= value >> 7
    value ^= value << 17 & MASK64
    return value & MASK64


def format_loss(value: int) -> str:
    negative = value < 0
    magnitude = -value if negative else value
    scaled, remainder = divmod(magnitude * 10_000, FP_ONE)
    half = FP_ONE >> 1
    if remainder > half or (remainder == half and scaled & 1):
        scaled += 1
    text = f"{scaled // 10_000}.{scaled % 10_000:04d}"
    return f"-{text}" if negative else text


class TrainingPrimitiveFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = (DIRECTORY / "primitives-input.bin").read_bytes()
        cls.expected = (DIRECTORY / "primitives-expected.bin").read_bytes()
        if len(cls.payload) % 33 or len(cls.expected) % 32:
            raise AssertionError("fixture record size differs")
        if len(cls.payload) // 33 != len(cls.expected) // 32:
            raise AssertionError("fixture record counts differ")

    def records(self):
        for index in range(len(self.payload) // 33):
            raw = self.payload[index * 33 : (index + 1) * 33]
            result = self.expected[index * 32 : (index + 1) * 32]
            yield raw[0], struct.unpack_from("<4Q", raw, 1), result

    def test_fixture_hashes_and_counts_are_pinned(self) -> None:
        self.assertEqual(len(self.payload) // 33, 583)
        self.assertEqual(
            hashlib.sha256(self.payload).hexdigest(),
            "f001ad417c4c93eca58a322f4d5931cf49b967e26a5967b0d8b472ec27ed701b",
        )
        self.assertEqual(
            hashlib.sha256(self.expected).hexdigest(),
            "2f6145d4b81fd76d611df7ba74c195e489c1aab277882f856d6d8060eafe8779",
        )

    def test_machin_pi_is_pinned_exactly(self) -> None:
        seen = 0
        for operation, _operands, result in self.records():
            if operation != 31:
                continue
            self.assertEqual(
                struct.unpack_from("<q", result)[0],
                884_279_719_003_552,
            )
            self.assertFalse(any(result[8:]))
            seen += 1
        self.assertEqual(seen, 1)

    def test_loss_text_uses_exact_ties_to_even(self) -> None:
        seen = 0
        for operation, operands, result in self.records():
            if operation != 29:
                continue
            value = struct.unpack("<q", struct.pack("<Q", operands[0]))[0]
            length = result[0]
            self.assertEqual(result[1 : 1 + length].decode("ascii"), format_loss(value))
            self.assertFalse(any(result[1 + length :]))
            seen += 1
        self.assertEqual(seen, 68)

    def test_f12_rounding_matches_independent_python(self) -> None:
        seen = 0
        for operation, operands, result in self.records():
            if operation != 30:
                continue
            value = struct.unpack("<q", struct.pack("<Q", operands[0]))[0]
            rounded, saturated = mgw_precision.round_q1648(value, 12)
            self.assertEqual(struct.unpack_from("<q", result)[0], rounded)
            self.assertEqual(result[8], saturated)
            self.assertFalse(any(result[9:]))
            seen += 1
        self.assertEqual(seen, 117)

    def test_shuffle_matches_independent_xorshift_fisher_yates(self) -> None:
        seen = 0
        for operation, operands, result in self.records():
            if operation != 28:
                continue
            state, length = operands[:2]
            values = list(range(8))
            for index in range(length - 1, 0, -1):
                state = xorshift(state)
                selected = state % (index + 1)
                values[index], values[selected] = values[selected], values[index]
            self.assertEqual(struct.unpack_from("<Q", result)[0], state)
            self.assertEqual(list(result[8:16]), values)
            self.assertEqual(result[16], length)
            self.assertFalse(any(result[17:]))
            seen += 1
        self.assertEqual(seen, 93)

    def test_zero_deviation_gaussian_still_consumes_twelve_draws(self) -> None:
        seen = 0
        for operation, operands, result in self.records():
            if operation != 27 or operands[2] != 0:
                continue
            state = operands[0]
            for _ in range(12):
                state = xorshift(state)
            mean = struct.unpack("<q", struct.pack("<Q", operands[1]))[0]
            self.assertEqual(struct.unpack_from("<Q", result)[0], state)
            self.assertEqual(struct.unpack_from("<q", result, 8)[0], mean)
            self.assertFalse(any(result[16:]))
            seen += 1
        self.assertEqual(seen, 5)


if __name__ == "__main__":
    unittest.main()
