#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Validate the canonical eight-command Brainfuck release artifact."""

from __future__ import annotations

import argparse
from pathlib import Path


COMMANDS = frozenset(b"><+-.,[]")
ALLOWED = COMMANDS | {0x0A}
RENDER_WIDTH = 120


def check(path: Path) -> tuple[int, int]:
    stack: list[int] = []
    opcodes = 0
    max_depth = 0
    offset = 0
    final_byte: int | None = None
    current_line_length = 0
    pending_line_length: int | None = None
    completed_lines = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            final_byte = chunk[-1]
            invalid = chunk.translate(None, b"><+-.,[]\n")
            if invalid:
                local = next(
                    index
                    for index, byte in enumerate(chunk)
                    if byte not in ALLOWED
                )
                raise ValueError(
                    f"forbidden byte 0x{chunk[local]:02x} "
                    f"at source offset {offset + local}"
                )
            opcodes += sum(chunk.count(bytes((command,))) for command in COMMANDS)

            segments = chunk.split(b"\n")
            for segment in segments[:-1]:
                current_line_length += len(segment)
                if not 1 <= current_line_length <= RENDER_WIDTH:
                    raise ValueError(
                        f"line {completed_lines + 1} has "
                        f"{current_line_length} commands; expected 1..{RENDER_WIDTH}"
                    )
                if (
                    pending_line_length is not None
                    and pending_line_length != RENDER_WIDTH
                ):
                    raise ValueError(
                        f"non-final line {completed_lines} has "
                        f"{pending_line_length} commands; expected {RENDER_WIDTH}"
                    )
                pending_line_length = current_line_length
                completed_lines += 1
                current_line_length = 0
            current_line_length += len(segments[-1])
            if current_line_length > RENDER_WIDTH:
                raise ValueError(
                    f"line {completed_lines + 1} exceeds {RENDER_WIDTH} commands"
                )

            cursor = 0
            while cursor < len(chunk):
                opening = chunk.find(b"[", cursor)
                closing = chunk.find(b"]", cursor)
                if opening < 0 and closing < 0:
                    break
                if closing < 0 or (opening >= 0 and opening < closing):
                    stack.append(offset + opening)
                    max_depth = max(max_depth, len(stack))
                    cursor = opening + 1
                else:
                    if not stack:
                        raise ValueError(
                            f"unmatched ] at source offset {offset + closing}"
                        )
                    stack.pop()
                    cursor = closing + 1
            offset += len(chunk)

    if offset == 0:
        raise ValueError("artifact is empty")
    if final_byte != 0x0A:
        raise ValueError("artifact must end with LF")
    if current_line_length != 0 or pending_line_length is None:
        raise ValueError("artifact has an invalid final rendered line")
    if stack:
        raise ValueError(f"unmatched [ at source offset {stack[-1]}")
    if opcodes == 0:
        raise ValueError("artifact contains no Brainfuck commands")
    return opcodes, max_depth


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    try:
        opcodes, max_depth = check(args.artifact)
    except (OSError, ValueError) as error:
        print(f"ARTIFACT_RESULT=FAIL: {error}")
        return 1
    print(f"artifact={args.artifact}")
    print(f"opcodes={opcodes}")
    print(f"max_bracket_depth={max_depth}")
    print("ARTIFACT_RESULT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
