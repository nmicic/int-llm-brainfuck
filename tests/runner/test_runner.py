#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Differential semantic gates for both BF8 interpreters."""

from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = (sys.executable, str(ROOT / "reference/bfi_ref.py"))
REFERENCE_OPT = (*REFERENCE, "--opt")
ERROR_CLASS = re.compile(rb"^BF_ERROR ([a-z_]+):")
STATS = re.compile(
    rb"^BF_STATS elapsed_seconds=[0-9]+(?:\.[0-9]+)? "
    rb"executed_opcodes=([0-9]+) max_cell=([0-9]+)\n$"
)
TAPE_CELLS = 4_194_304
RUNNER = ""


class QueueSourceBuilder:
    """Tiny independent emitter for generic overlapping queue-shift probes."""

    def __init__(self) -> None:
        self.pointer = 0
        self.source: list[str] = []

    def emit(self, commands: str) -> None:
        self.source.append(commands)

    def move_to(self, target: int) -> None:
        delta = target - self.pointer
        self.emit(">" * delta if delta >= 0 else "<" * -delta)
        self.pointer = target

    def clear(self, target: int) -> None:
        self.move_to(target)
        self.emit("[-]")

    def move_byte(self, source: int, destination: int) -> None:
        anchor = self.pointer
        self.clear(destination)
        self.move_to(source)
        self.emit("[-")
        self.move_to(destination)
        self.emit("+")
        self.move_to(source)
        self.emit("]")
        self.move_to(anchor)

    def queue_shift(
        self,
        start: int,
        length: int,
        stride: int,
        *,
        left: bool,
    ) -> None:
        anchor = self.pointer
        self.emit("+-")
        if left:
            self.move_to(start + stride)
            for source in range(start + stride, start + length):
                self.move_byte(source, source - stride)
                if source + 1 < start + length:
                    self.move_to(source + 1)
            for cell in range(start + length - stride, start + length):
                self.clear(cell)
        else:
            self.move_to(start + length - stride - 1)
            for source in range(
                start + length - stride - 1, start - 1, -1
            ):
                self.move_byte(source, source + stride)
                if source > start:
                    self.move_to(source - 1)
            for cell in range(start, start + stride):
                self.clear(cell)
        self.move_to(anchor)
        self.emit("+-")

    def program(
        self,
        start: int,
        length: int,
        stride: int,
        *,
        left: bool,
    ) -> bytes:
        self.move_to(start)
        for offset in range(length):
            self.emit(",")
            if offset + 1 < length:
                self.move_to(start + offset + 1)
        self.move_to(0)
        # Force both "+-" delimiters to coalesce with adjacent cell runs.
        self.emit("+")
        self.queue_shift(start, length, stride, left=left)
        self.emit("-")
        self.move_to(start)
        for offset in range(length):
            self.emit(".")
            if offset + 1 < length:
                self.move_to(start + offset + 1)
        self.move_to(0)
        return ("".join(self.source) + "\n").encode("ascii")


def invoke(command: tuple[str, ...], source: bytes, data: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    with tempfile.NamedTemporaryFile(suffix=".bf", delete=False) as stream:
        stream.write(source)
        path = stream.name
    try:
        return subprocess.run(
            (*command, path),
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=45,
        )
    finally:
        os.unlink(path)


def error_class(result: subprocess.CompletedProcess[bytes]) -> bytes | None:
    match = ERROR_CLASS.match(result.stderr)
    return match.group(1) if match else None


class RunnerSemantics(unittest.TestCase):
    @property
    def engines(self) -> tuple[tuple[str, ...], ...]:
        return (
            REFERENCE,
            REFERENCE_OPT,
            (RUNNER, "--no-opt"),
            (RUNNER,),
        )

    def assert_all_success(self, source: bytes, expected: bytes, data: bytes = b"") -> None:
        results = [invoke(engine, source, data) for engine in self.engines]
        for engine, result in zip(self.engines, results, strict=True):
            with self.subTest(engine=engine):
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, expected)
                self.assertEqual(result.stderr, b"")

    def assert_all_error(self, source: bytes, expected_class: bytes) -> None:
        results = [invoke(engine, source) for engine in self.engines]
        baseline = results[0]
        for engine, result in zip(self.engines, results, strict=True):
            with self.subTest(engine=engine):
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.returncode, baseline.returncode)
                self.assertEqual(result.stdout, baseline.stdout)
                self.assertEqual(error_class(result), expected_class)

    def test_wrapping_and_loop_entry(self) -> None:
        self.assert_all_success(b"-.\n", b"\xff")
        self.assert_all_success(b"-+.\n", b"\x00")
        self.assert_all_success(b"[+].\n", b"\x00")
        self.assert_all_success(b"+[>+<-]>.\n", b"\x01")

    def test_nested_loops(self) -> None:
        self.assert_all_success(b"++[>++[>+++<-]<-]>>.\n", b"\x0c")

    def test_all_binary_bytes_and_eof_zero(self) -> None:
        payload = bytes(range(256))
        self.assert_all_success(b",." * 256 + b"\n", payload, payload)
        self.assert_all_success(b",.\n", b"\x00")

    def test_pointer_underflow_and_optimized_loop_fault(self) -> None:
        self.assert_all_error(b"<\n", b"pointer_underflow")
        self.assert_all_error(b"+<\n", b"pointer_underflow")
        self.assert_all_error(b"+[<+>-]\n", b"pointer_underflow")

    def test_pointer_overflow(self) -> None:
        self.assert_all_error(
            b"+" + b">" * TAPE_CELLS + b"\n", b"pointer_overflow"
        )

    def test_bracket_rejection(self) -> None:
        self.assert_all_error(b"[\n", b"bracket_mismatch")
        self.assert_all_error(b"]\n", b"bracket_mismatch")
        self.assert_all_error(b"[[]\n", b"bracket_mismatch")

    def test_every_invalid_source_class(self) -> None:
        for source in (b"+\r\n", b"+ +\n", "é".encode(), b"Brainfuck prose\n"):
            with self.subTest(source=source):
                self.assert_all_error(source, b"source_invalid")

    def test_transfer_and_run_optimizations_are_differential(self) -> None:
        cases = (
            b"+++++[->++>---<<]>.>.\n",
            b"---[+>+<]>.\n",
            b"++++[->+>++>+++<<<]>>>.<<.>.\n",
            b"++++++++++-----+++++>><<.\n",
        )
        rng = random.Random(0xBFA8)
        for _ in range(40):
            count = rng.randrange(1, 255)
            factor = rng.randrange(-15, 16)
            init = b"+" * count
            body = b"-" + b">" + (b"+" * factor if factor >= 0 else b"-" * -factor) + b"<"
            cases += (init + b"[" + body + b"]>.\n",)
        for source in cases:
            with self.subTest(source_length=len(source)):
                reference = invoke(REFERENCE, source)
                plain = invoke((RUNNER, "--no-opt"), source)
                optimized = invoke((RUNNER,), source)
                self.assertEqual(plain.returncode, reference.returncode)
                self.assertEqual(optimized.returncode, reference.returncode)
                self.assertEqual(plain.stdout, reference.stdout)
                self.assertEqual(optimized.stdout, reference.stdout)
                self.assertEqual(error_class(plain), error_class(reference))
                self.assertEqual(error_class(optimized), error_class(reference))

    def test_stats_are_exact_and_do_not_change_stdout(self) -> None:
        source = b"+++[->++<]>.\n"
        normal = invoke((RUNNER,), source)
        measured = invoke((RUNNER, "--stats"), source)
        plain = invoke((RUNNER, "--no-opt", "--stats"), source)
        self.assertEqual(normal.stdout, b"\x06")
        self.assertEqual(measured.stdout, normal.stdout)
        self.assertEqual(plain.stdout, normal.stdout)
        optimized_match = STATS.fullmatch(measured.stderr)
        plain_match = STATS.fullmatch(plain.stderr)
        self.assertIsNotNone(optimized_match, measured.stderr)
        self.assertIsNotNone(plain_match, plain.stderr)
        assert optimized_match is not None and plain_match is not None
        # Three '+' plus '[' plus 3 * ('-' '>' '+' '+' '<' ']') plus '>' '.'.
        self.assertEqual(int(optimized_match.group(1)), 24)
        self.assertEqual(optimized_match.group(1), plain_match.group(1))
        self.assertEqual(int(optimized_match.group(2)), 1)
        self.assertEqual(optimized_match.group(2), plain_match.group(2))

    def test_overlapping_queue_shift_optimization_is_differential(self) -> None:
        payload = bytes(
            (0, 1, 2, 127, 128, 254, 255, 19, 0, 211, 7, 88, 4, 0, 93)
        )
        stride = 3
        for left in (True, False):
            with self.subTest(direction="left" if left else "right"):
                source = QueueSourceBuilder().program(
                    17, len(payload), stride, left=left
                )
                expected = (
                    payload[stride:] + bytes(stride)
                    if left
                    else bytes(stride) + payload[:-stride]
                )
                reference = invoke(REFERENCE, source, payload)
                plain = invoke((RUNNER, "--no-opt", "--stats"), source, payload)
                optimized = invoke((RUNNER, "--stats"), source, payload)
                self.assertEqual(reference.returncode, 0, reference.stderr)
                self.assertEqual(plain.returncode, 0, plain.stderr)
                self.assertEqual(optimized.returncode, 0, optimized.stderr)
                self.assertEqual(reference.stdout, expected)
                self.assertEqual(plain.stdout, expected)
                self.assertEqual(optimized.stdout, expected)
                plain_stats = STATS.fullmatch(plain.stderr)
                optimized_stats = STATS.fullmatch(optimized.stderr)
                self.assertIsNotNone(plain_stats, plain.stderr)
                self.assertIsNotNone(optimized_stats, optimized.stderr)
                assert plain_stats is not None and optimized_stats is not None
                self.assertEqual(
                    optimized_stats.group(1), plain_stats.group(1)
                )
                self.assertEqual(
                    optimized_stats.group(2), plain_stats.group(2)
                )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    arguments, unittest_args = parser.parse_known_args()
    global RUNNER
    RUNNER = str(Path(arguments.runner).resolve())
    if not Path(RUNNER).is_file():
        parser.error(f"runner does not exist: {RUNNER}")
    program = unittest.main(argv=[sys.argv[0], *unittest_args], exit=False)
    return 0 if program.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
