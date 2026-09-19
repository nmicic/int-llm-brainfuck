#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Curated binary differential gate for the BF integer substrate."""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ""
ORACLE = ""
PROGRAM = Path()
REFERENCE = ""
MASK64 = (1 << 64) - 1
OUTPUT_SIZES = {
    1: 8, 2: 8, 3: 8, 4: 1, 5: 1, 6: 1, 7: 8, 8: 8,
    9: 8, 10: 1, 11: 8, 12: 8, 13: 16, 14: 8, 15: 8, 16: 8,
    17: 8, 18: 8, 19: 8,
    20: 16,
    21: 21, 22: 16, 23: 8,
}


def record(operation: int, left: int = 0, right: int = 0) -> bytes:
    return bytes((operation,)) + struct.pack("<QQ", left & MASK64, right & MASK64)


def curated_records() -> list[bytes]:
    records: list[bytes] = []
    pairs = (
        (0, 0),
        (1, 1),
        (0xFF, 1),
        (0xFFFFFFFFFFFFFFFF, 1),
        (0x0123456789ABCDEF, 0xFEDCBA9876543210),
        (0x7FFFFFFFFFFFFFFF, 0x8000000000000000),
    )
    for operation in (1, 2, 4, 5, 6, 11):
        records.extend(record(operation, a, b) for a, b in pairs)
    records.extend(record(3, value) for value in (0, 1, MASK64, 1 << 63))
    for operation in (7, 8, 9):
        for value in (0x8123456789ABCDEF, MASK64):
            for count in (0, 1, 7, 8, 13, 17, 31, 63, 64, 65):
                records.append(record(operation, value, count))
    records.extend(record(10, value) for value in (0, 1, 2, 1 << 63, MASK64))
    records.extend(
        record(12, seed)
        for seed in (42, 1, 1 << 63, MASK64, 0x123456789ABCDEF0)
    )
    signed_pairs = (
        (0, 0),
        (1, -1),
        (-1, -1),
        ((1 << 63) - 1, -1),
        (-(1 << 63), 1),
        (-(1 << 63), -1),
        (0x123456789, -0x2345),
    )
    records.extend(record(13, a, b) for a, b in signed_pairs)
    packed = (
        (0, 0),
        (1, -1),
        (-1, 1),
        (1 << 48, 4096),
        (-(1 << 48), -4096),
        (0x123456789ABC, -1234),
    )
    records.extend(record(14, a, q & 0xFFFF) for a, q in packed)
    fixed_pairs = (
        (0, 0),
        (1, -1),
        (1 << 48, 1 << 48),
        (-(1 << 48), 1 << 47),
        ((1 << 48) + 1, -((1 << 48) - 1)),
    )
    records.extend(record(15, a, b) for a, b in fixed_pairs)
    divisions = (
        (0, 1),
        (1 << 48, 1 << 48),
        (1 << 48, 3 << 48),
        (-(1 << 48), 3 << 48),
        ((7 << 48) + 123, -((2 << 48) + 1)),
    )
    records.extend(record(16, a, b) for a, b in divisions)
    records.extend(
        record(17, value)
        for value in (0, -1, 1, 2, 1 << 48, 8 << 48, (1 << 63) - 1)
    )
    records.extend(
        record(18, value)
        for value in (0, 1, -1, 10 << 48, (10 << 48) + 1, -(10 << 48), -(10 << 48) - 1)
    )
    records.extend(
        record(19, state, byte)
        for state, byte in (
            (0xCBF29CE484222325, 0),
            (0xCBF29CE484222325, 0xFF),
            (0, 0x41),
            (MASK64, 0x0A),
        )
    )
    records.extend(record(20, seed) for seed in (42, 1, 1 << 63, MASK64))
    records.extend(record(21, value) for value in (0, 1, 9, 10, 99, 100, 1 << 63, MASK64))
    records.extend(record(22, value) for value in (0, 1, 0xF, 0x10, 0x0123456789ABCDEF, MASK64))
    records.extend(
        record(23, code & 0xFFFF)
        for code in (0, 1, -1, 15, 16, 255, 256, 32767, -32768, -32767)
    )
    return records


def reference_records() -> list[bytes]:
    """One nontrivial record per operation for the small interpreter lane."""
    return [
        record(1, MASK64, 1),
        record(2, 0, 1),
        record(3, 1 << 63),
        record(4, 0x1234, 0x1234),
        record(5, 0, MASK64),
        record(6, -1, 1),
        record(7, 0x8123456789ABCDEF, 13),
        record(8, 0x8123456789ABCDEF, 7),
        record(9, 0x8123456789ABCDEF, 7),
        record(10, 0x1000),
        record(11, 0xAAAAAAAAAAAAAAAA, 0x5555555555555555),
        record(12, 42),
        record(13, -0x12345, 0x234),
        record(14, 0x123456789ABC, (-1234) & 0xFFFF),
        record(15, -(1 << 48), 1 << 47),
        record(16, 1 << 48, 3 << 48),
        record(17, 8 << 48),
        record(18, -(1 << 48)),
        record(19, 0xCBF29CE484222325, 0x41),
        record(20, 42),
        record(21, MASK64),
        record(22, 0x0123456789ABCDEF),
        record(23, (-32768) & 0xFFFF),
    ]


def invoke(command: tuple[str, ...], payload: bytes, timeout: int) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        command,
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=timeout,
    )


class PrimitiveSmokeGate(unittest.TestCase):
    def test_curated_records_match_c_oracle(self) -> None:
        records = curated_records()
        payload = b"".join(records)
        oracle = invoke((ORACLE,), payload, 30)
        self.assertEqual(oracle.returncode, 0, oracle.stderr)
        actual = invoke((RUNNER, str(PROGRAM)), payload, 900)
        self.assertEqual(actual.returncode, 0, actual.stderr)
        self.assertEqual(actual.stderr, b"")
        actual_offset = 0
        expected_offset = 0
        for index, encoded in enumerate(records):
            operation = encoded[0]
            size = OUTPUT_SIZES[operation]
            expected = oracle.stdout[expected_offset : expected_offset + size]
            observed = actual.stdout[actual_offset : actual_offset + size]
            with self.subTest(record=index, operation=operation, operands=encoded[1:].hex()):
                self.assertEqual(observed, expected)
            expected_offset += size
            actual_offset += size
        self.assertEqual(actual_offset, len(actual.stdout))
        self.assertEqual(expected_offset, len(oracle.stdout))

    def test_independent_reference_lane(self) -> None:
        if not REFERENCE:
            self.skipTest("independent reference lane not requested")
        payload = b"".join(reference_records())
        oracle = invoke((ORACLE,), payload, 30)
        self.assertEqual(oracle.returncode, 0, oracle.stderr)
        reference = invoke(
            (sys.executable, REFERENCE, "--opt", str(PROGRAM)), payload, 900
        )
        self.assertEqual(reference.returncode, 0, reference.stderr)
        self.assertEqual(reference.stderr, b"")
        self.assertEqual(reference.stdout, oracle.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    arguments, unittest_args = parser.parse_known_args()
    global RUNNER, ORACLE, PROGRAM, REFERENCE
    RUNNER = str(Path(arguments.runner).resolve())
    ORACLE = str(Path(arguments.oracle).resolve())
    PROGRAM = arguments.program.resolve()
    if arguments.reference is not None:
        REFERENCE = str(arguments.reference.resolve())
    suite = unittest.main(argv=[sys.argv[0], *unittest_args], exit=False)
    return 0 if suite.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
