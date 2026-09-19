#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Deterministic Brainfuck macro emitter with checked pointer contracts."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import tempfile


COMMANDS = frozenset("><+-.,[]")


class BrainfuckBuilder:
    def __init__(
        self,
        pointer: int = 0,
        *,
        streaming: bool = False,
        direct_output: Path | None = None,
        count_only: bool = False,
        width: int = 120,
    ) -> None:
        if pointer < 0:
            raise ValueError("negative initial pointer")
        if direct_output is not None and streaming:
            raise ValueError("direct output and temporary streaming are exclusive")
        if count_only and (streaming or direct_output is not None):
            raise ValueError("count-only emission cannot store program source")
        if width <= 0:
            raise ValueError("render width must be positive")
        self.pointer = pointer
        self._chunks: list[str] = []
        self._stream = None
        self._count_only = count_only
        self._command_count = 0
        self._direct_output = Path(direct_output) if direct_output is not None else None
        self._direct_temporary: Path | None = None
        self._direct_width = width
        self._direct_buffer = bytearray()
        self._direct_wrote_source = False
        self._direct_published = False
        if self._direct_output is not None:
            self._direct_output.parent.mkdir(parents=True, exist_ok=True)
            direct_stream = tempfile.NamedTemporaryFile(
                mode="w+b",
                prefix=f".{self._direct_output.name}.",
                suffix=".tmp",
                dir=self._direct_output.parent,
                delete=False,
            )
            self._stream = direct_stream
            self._direct_temporary = Path(direct_stream.name)
        elif streaming:
            self._stream = tempfile.TemporaryFile(mode="w+b")

    def _flush_direct_block(self) -> None:
        if self._stream is None or self._direct_output is None:
            raise AssertionError("direct-output stream is absent")
        width = self._direct_width
        complete = len(self._direct_buffer) // width * width
        if complete == 0:
            return
        block = bytes(self._direct_buffer[:complete])
        del self._direct_buffer[:complete]
        lines = [
            block[offset : offset + width]
            for offset in range(0, len(block), width)
        ]
        self._stream.write(b"\n".join(lines) + b"\n")

    def close(self) -> None:
        stream = getattr(self, "_stream", None)
        if stream is not None and not stream.closed:
            stream.close()
        temporary = getattr(self, "_direct_temporary", None)
        published = getattr(self, "_direct_published", False)
        if temporary is not None and not published:
            temporary.unlink(missing_ok=True)

    def __del__(self) -> None:
        self.close()

    def emit(self, commands: str) -> None:
        invalid = set(commands) - COMMANDS
        if invalid:
            raise ValueError(f"macro emitted non-Brainfuck characters: {invalid!r}")
        if self._count_only:
            self._command_count += len(commands)
        elif self._direct_output is not None:
            encoded = commands.encode("ascii")
            self._direct_wrote_source |= bool(encoded)
            block_size = self._direct_width * 8192
            offset = 0
            while offset < len(encoded):
                available = block_size - len(self._direct_buffer)
                following = min(len(encoded), offset + available)
                self._direct_buffer.extend(encoded[offset:following])
                offset = following
                if len(self._direct_buffer) == block_size:
                    self._flush_direct_block()
        elif self._stream is None:
            self._chunks.append(commands)
        else:
            self._stream.write(commands.encode("ascii"))

    def move_to(self, address: int) -> None:
        if address < 0:
            raise ValueError("static pointer moved below zero")
        delta = address - self.pointer
        if self._count_only:
            self._command_count += abs(delta)
        elif delta > 0:
            self.emit(">" * delta)
        elif delta < 0:
            self.emit("<" * -delta)
        self.pointer = address

    @property
    def command_count(self) -> int:
        """Return the exact opcode count emitted so far without rendering."""
        if not self._count_only:
            raise RuntimeError("command count is available only in count-only mode")
        return self._command_count

    def clear_here(self) -> None:
        self.emit("[-]")

    def set_here(self, value: int) -> None:
        value &= 0xFF
        self.clear_here()
        if value <= 128:
            self.emit("+" * value)
        else:
            self.emit("-" * (256 - value))

    def clear(self, address: int) -> None:
        anchor = self.pointer
        self.move_to(address)
        self.clear_here()
        self.move_to(anchor)
        assert self.pointer == anchor

    def set_byte(self, address: int, value: int) -> None:
        anchor = self.pointer
        self.move_to(address)
        self.set_here(value)
        self.move_to(anchor)
        assert self.pointer == anchor

    def move_byte(self, source: int, destination: int) -> None:
        """Move one runtime byte into a known-zero destination."""
        if source == destination:
            return
        anchor = self.pointer
        self.move_to(destination)
        self.clear_here()
        self.move_to(source)
        self.emit("[")
        self.emit("-")
        self.move_to(destination)
        self.emit("+")
        self.move_to(source)
        self.emit("]")
        self.move_to(anchor)
        assert self.pointer == anchor

    def copy_byte(self, source: int, destination: int, temporary: int) -> None:
        """Copy a byte, preserving source; destination and temporary are reset."""
        if len({source, destination, temporary}) != 3:
            raise ValueError("copy_byte requires three distinct cells")
        anchor = self.pointer
        self.clear(destination)
        self.clear(temporary)
        self.move_to(source)
        self.emit("[")
        self.emit("-")
        self.move_to(destination)
        self.emit("+")
        self.move_to(temporary)
        self.emit("+")
        self.move_to(source)
        self.emit("]")
        self.move_to(temporary)
        self.emit("[")
        self.emit("-")
        self.move_to(source)
        self.emit("+")
        self.move_to(temporary)
        self.emit("]")
        self.move_to(anchor)
        assert self.pointer == anchor

    def compare_known_byte(
        self,
        address: int,
        expected: int,
        local_error: int,
    ) -> None:
        """Compare in place, write the expected constant, and return at ``address``.

        ``local_error`` is set to one on mismatch.  It may already be one.
        A matching input byte is therefore preserved.  A mismatch is replaced
        by ``expected``, but the caller must reject that path before using the
        normalized image.
        """
        if address == local_error:
            raise ValueError("comparison cell overlaps local error cell")
        self.move_to(address)
        expected &= 0xFF
        if expected <= 128:
            self.emit("-" * expected)
        else:
            self.emit("+" * (256 - expected))
        self.emit("[")
        self.clear_here()
        self.move_to(local_error)
        self.set_here(1)
        self.move_to(address)
        self.emit("]")
        self.set_here(expected)
        assert self.pointer == address

    def if_nonzero_once(self, flag: int, body: Callable[["BrainfuckBuilder"], None]) -> None:
        """Run ``body`` once when flag is nonzero, clearing flag first.

        The body must return to ``flag`` without modifying it; otherwise the
        closing bracket would observe a corrupted loop-control cell.
        """
        anchor = self.pointer
        self.move_to(flag)
        self.emit("[")
        self.clear_here()
        body_entry = self.pointer
        body(self)
        if self.pointer != body_entry:
            raise AssertionError(
                f"conditional body changed pointer {body_entry} -> {self.pointer}"
            )
        self.emit("]")
        self.move_to(anchor)
        assert self.pointer == anchor

    def print_constant(self, data: bytes, output_cell: int) -> None:
        """Print allowed formatting/label bytes from a reusable tape cell."""
        anchor = self.pointer
        self.move_to(output_cell)
        current = 0
        self.clear_here()
        for byte in data:
            forward = (byte - current) & 0xFF
            backward = (current - byte) & 0xFF
            if forward <= backward:
                self.emit("+" * forward)
            else:
                self.emit("-" * backward)
            self.emit(".")
            current = byte
        self.clear_here()
        self.move_to(anchor)
        assert self.pointer == anchor

    def render(self, width: int = 120) -> bytes:
        if width <= 0:
            raise ValueError("render width must be positive")
        if self._count_only:
            raise RuntimeError("count-only emission has no program source")
        if self._direct_output is not None:
            if width != self._direct_width or not self._direct_published:
                raise RuntimeError("direct output must be published at its fixed width")
            return self._direct_output.read_bytes()
        if self._stream is None:
            source = "".join(self._chunks)
        else:
            position = self._stream.tell()
            self._stream.seek(0)
            source = self._stream.read().decode("ascii")
            self._stream.seek(position)
        if set(source) - COMMANDS:
            raise AssertionError("non-command reached final Brainfuck source")
        lines = [source[offset : offset + width] for offset in range(0, len(source), width)]
        if not lines:
            lines = [""]
        return ("\n".join(lines) + "\n").encode("ascii")

    def write(self, path: Path, width: int = 120) -> None:
        if width <= 0:
            raise ValueError("render width must be positive")
        if self._count_only:
            raise RuntimeError("count-only emission has no program source")
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._direct_output is not None:
            if self._stream is None or self._direct_temporary is None:
                raise AssertionError("direct-output stream is absent")
            if path.resolve() != self._direct_output.resolve():
                raise ValueError("direct output must be published to its configured path")
            if width != self._direct_width:
                raise ValueError("direct output width differs from its configured width")
            if self._direct_published:
                raise RuntimeError("direct output was already published")
            self._flush_direct_block()
            if self._direct_buffer:
                self._stream.write(bytes(self._direct_buffer) + b"\n")
                self._direct_buffer.clear()
            elif not self._direct_wrote_source:
                self._stream.write(b"\n")
            self._stream.flush()
            os.fsync(self._stream.fileno())
            self._stream.close()
            os.replace(self._direct_temporary, self._direct_output)
            self._direct_published = True
            return
        if self._stream is None:
            path.write_bytes(self.render(width))
            return

        self._stream.flush()
        self._stream.seek(0)
        block_size = width * 8192
        wrote_source = False
        with path.open("wb") as output:
            while True:
                block = self._stream.read(block_size)
                if not block:
                    break
                wrote_source = True
                lines = [
                    block[offset : offset + width]
                    for offset in range(0, len(block), width)
                ]
                output.write(b"\n".join(lines) + b"\n")
            if not wrote_source:
                output.write(b"\n")
