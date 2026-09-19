#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Streaming release-source linter tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.check_bf import check


class StreamingSourceCheck(unittest.TestCase):
    def write(self, directory: str, payload: bytes) -> Path:
        path = Path(directory) / "program.bf"
        path.write_bytes(payload)
        return path

    def test_balanced_program_across_chunk_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = b"[" + b"+" * ((1 << 20) + 7) + b"]"
            payload = b"\n".join(
                source[offset : offset + 120]
                for offset in range(0, len(source), 120)
            ) + b"\n"
            opcodes, depth = check(self.write(directory, payload))
            self.assertEqual(opcodes, len(source))
            self.assertEqual(depth, 1)

    def test_reports_first_invalid_source_offset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            full_lines, remainder = divmod(1 << 20, 121)
            prefix = (b"+" * 120 + b"\n") * full_lines + b"+" * remainder
            self.assertEqual(len(prefix), 1 << 20)
            payload = prefix + b" \r\n"
            with self.assertRaisesRegex(
                ValueError, rf"forbidden byte 0x20 at source offset {1 << 20}"
            ):
                check(self.write(directory, payload))

    def test_rejects_unmatched_brackets_and_missing_final_lf(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "unmatched"):
                check(self.write(directory, b"[]]\n"))
            with self.assertRaisesRegex(ValueError, "end with LF"):
                check(self.write(directory, b"+"))

    def test_rejects_noncanonical_line_width(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "expected 1..120"):
                check(self.write(directory, b"+" * 121 + b"\n"))
            with self.assertRaisesRegex(ValueError, "non-final line"):
                check(self.write(directory, b"+\n+\n"))


if __name__ == "__main__":
    unittest.main()
