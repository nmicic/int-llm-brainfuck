#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Determinism checks for in-memory and disk-streaming BF emission."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bfgen import BrainfuckBuilder  # noqa: E402


class BuilderStreaming(unittest.TestCase):
    def test_count_only_matches_normal_emission_without_storing_source(self) -> None:
        normal = BrainfuckBuilder(pointer=7)
        counter = BrainfuckBuilder(pointer=7, count_only=True)

        for builder in (normal, counter):
            builder.emit("++[->+<]")
            builder.move_to(1_000_007)
            builder.clear_here()
            builder.move_to(3)
            builder.emit(".,")

        normal_commands = normal.render().replace(b"\n", b"")
        self.assertEqual(counter.command_count, len(normal_commands))
        self.assertEqual(counter.pointer, normal.pointer)
        self.assertEqual(counter._chunks, [])
        with self.assertRaisesRegex(RuntimeError, "no program source"):
            counter.render()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "no program source"):
                counter.write(Path(directory) / "count-only.bf")

    def test_count_only_rejects_storage_modes(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot store"):
            BrainfuckBuilder(streaming=True, count_only=True)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "cannot store"):
                BrainfuckBuilder(
                    direct_output=Path(directory) / "program.bf",
                    count_only=True,
                )

    def test_streaming_write_matches_in_memory_render_across_line_boundaries(self) -> None:
        chunks = (">" * 17, "[<+>-]", ".," * 31, "+" * 123, "[-]")
        in_memory = BrainfuckBuilder()
        streaming = BrainfuckBuilder(streaming=True)
        for chunk in chunks:
            in_memory.emit(chunk)
            streaming.emit(chunk)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "program.bf"
            streaming.write(output, width=19)
            self.assertEqual(output.read_bytes(), in_memory.render(width=19))
        streaming.close()

    def test_empty_stream_has_one_lf(self) -> None:
        streaming = BrainfuckBuilder(streaming=True)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "empty.bf"
            streaming.write(output)
            self.assertEqual(output.read_bytes(), b"\n")
        streaming.close()

    def test_direct_output_matches_in_memory_render(self) -> None:
        chunks = (
            ">" * 17,
            "[<+>-]",
            ".," * 31,
            "+" * 123,
            "<>" * 100_000,
            "[-]",
        )
        in_memory = BrainfuckBuilder()
        for chunk in chunks:
            in_memory.emit(chunk)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "direct.bf"
            direct = BrainfuckBuilder(direct_output=output, width=19)
            try:
                for chunk in chunks:
                    direct.emit(chunk)
                direct.write(output, width=19)
                self.assertEqual(output.read_bytes(), in_memory.render(width=19))
                self.assertEqual(direct.render(width=19), in_memory.render(width=19))
            finally:
                direct.close()

    def test_unpublished_direct_output_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "never-published.bf"
            direct = BrainfuckBuilder(direct_output=output)
            temporary = direct._direct_temporary
            self.assertIsNotNone(temporary)
            direct.emit(">+")
            direct.close()
            self.assertFalse(output.exists())
            self.assertFalse(temporary.exists())


if __name__ == "__main__":
    unittest.main()
