#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Small independent interpreter for the repository's pinned BF8 machine."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path


TAPE_CELLS = 4_194_304
COMMANDS = frozenset(b"><+-.,[]")
LF = 0x0A


class BFError(Exception):
    """An execution error with a stable differential-test class."""

    def __init__(self, error_class: str, detail: str, status: int) -> None:
        super().__init__(detail)
        self.error_class = error_class
        self.detail = detail
        self.status = status


@dataclass(frozen=True)
class TransferLoop:
    closing: int
    direction: int
    minimum: int
    maximum: int
    terms: tuple[tuple[int, int], ...]


def recognize_transfer(
    program: bytes, jumps: list[int], opening: int
) -> TransferLoop | None:
    """Recognize one flat affine loop using ordinary BF8 semantics."""
    closing = jumps[opening]
    relative = 0
    minimum = 0
    maximum = 0
    terms: dict[int, int] = {}
    for command in program[opening + 1 : closing]:
        if command == ord(">"):
            relative += 1
            maximum = max(maximum, relative)
        elif command == ord("<"):
            relative -= 1
            minimum = min(minimum, relative)
        elif command == ord("+"):
            terms[relative] = terms.get(relative, 0) + 1
        elif command == ord("-"):
            terms[relative] = terms.get(relative, 0) - 1
        else:
            return None
    if relative != 0:
        return None
    origin = terms.get(0, 0) & 0xFF
    if origin == 0xFF:
        direction = -1
    elif origin == 1:
        direction = 1
    else:
        return None
    updates = tuple(
        (offset, delta & 0xFF)
        for offset, delta in sorted(terms.items())
        if offset != 0 and (delta & 0xFF) != 0
    )
    return TransferLoop(closing, direction, minimum, maximum, updates)


def load_program(path: Path) -> tuple[bytes, list[int]]:
    try:
        source = path.read_bytes()
    except OSError as error:
        raise BFError("io", f"cannot read program: {error}", 4) from error

    program = bytearray()
    offsets: list[int] = []
    for offset, byte in enumerate(source):
        if byte == LF:
            continue
        if byte not in COMMANDS:
            raise BFError(
                "source_invalid",
                f"forbidden byte 0x{byte:02x} at source offset {offset}",
                2,
            )
        program.append(byte)
        offsets.append(offset)

    jumps = [-1] * len(program)
    stack: list[int] = []
    for index, command in enumerate(program):
        if command == ord("["):
            stack.append(index)
        elif command == ord("]"):
            if not stack:
                raise BFError(
                    "bracket_mismatch",
                    f"unmatched ] at source offset {offsets[index]}",
                    2,
                )
            opening = stack.pop()
            jumps[opening] = index
            jumps[index] = opening
    if stack:
        opening = stack[-1]
        raise BFError(
            "bracket_mismatch",
            f"unmatched [ at source offset {offsets[opening]}",
            2,
        )
    return bytes(program), jumps


def execute(program: bytes, jumps: list[int], *, optimize: bool = False) -> None:
    tape = bytearray(TAPE_CELLS)
    pointer = 0
    pc = 0
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    transfer_cache: dict[int, TransferLoop | None] = {}

    try:
        while pc < len(program):
            command = program[pc]
            if optimize and (command == ord("+") or command == ord("-")):
                delta = 0
                while pc < len(program) and program[pc] in (ord("+"), ord("-")):
                    delta += 1 if program[pc] == ord("+") else -1
                    pc += 1
                tape[pointer] = (tape[pointer] + delta) & 0xFF
                continue
            if optimize and (command == ord(">") or command == ord("<")):
                relative = 0
                minimum = 0
                maximum = 0
                while pc < len(program) and program[pc] in (ord(">"), ord("<")):
                    relative += 1 if program[pc] == ord(">") else -1
                    minimum = min(minimum, relative)
                    maximum = max(maximum, relative)
                    pc += 1
                if pointer + minimum < 0:
                    raise BFError(
                        "pointer_underflow", "pointer moved before tape", 3
                    )
                if pointer + maximum >= TAPE_CELLS:
                    raise BFError(
                        "pointer_overflow", "pointer moved past tape", 3
                    )
                pointer += relative
                continue
            if command == ord(">"):
                if pointer == TAPE_CELLS - 1:
                    raise BFError("pointer_overflow", "pointer moved past tape", 3)
                pointer += 1
            elif command == ord("<"):
                if pointer == 0:
                    raise BFError("pointer_underflow", "pointer moved before tape", 3)
                pointer -= 1
            elif command == ord("+"):
                tape[pointer] = (tape[pointer] + 1) & 0xFF
            elif command == ord("-"):
                tape[pointer] = (tape[pointer] - 1) & 0xFF
            elif command == ord("."):
                stdout.write(bytes((tape[pointer],)))
            elif command == ord(","):
                value = stdin.read(1)
                tape[pointer] = value[0] if value else 0
            elif command == ord("["):
                if tape[pointer] == 0:
                    pc = jumps[pc] + 1
                    continue
                if optimize:
                    if pc not in transfer_cache:
                        transfer_cache[pc] = recognize_transfer(program, jumps, pc)
                    transfer = transfer_cache[pc]
                    if transfer is not None:
                        if pointer + transfer.minimum < 0:
                            raise BFError(
                                "pointer_underflow",
                                "pointer moved before tape",
                                3,
                            )
                        if pointer + transfer.maximum >= TAPE_CELLS:
                            raise BFError(
                                "pointer_overflow",
                                "pointer moved past tape",
                                3,
                            )
                        initial = tape[pointer]
                        iterations = (
                            initial
                            if transfer.direction < 0
                            else 256 - initial
                        )
                        for offset, delta in transfer.terms:
                            target = pointer + offset
                            tape[target] = (
                                tape[target] + delta * iterations
                            ) & 0xFF
                        tape[pointer] = 0
                        pc = transfer.closing + 1
                        continue
            elif command == ord("]") and tape[pointer] != 0:
                # The BF command following '[' is the loop target.  This also
                # pins dynamic-opcode counting in the optimized interpreter.
                pc = jumps[pc] + 1
                continue
            pc += 1
        stdout.flush()
    except OSError as error:
        raise BFError("io", f"binary I/O failed: {error}", 4) from error


def main(argv: list[str]) -> int:
    optimize = False
    if len(argv) == 2:
        path = argv[1]
    elif len(argv) == 3 and argv[1] == "--opt":
        optimize = True
        path = argv[2]
    else:
        print("BF_ERROR usage: usage: bfi_ref.py [--opt] PROGRAM", file=sys.stderr)
        return 64
    try:
        program, jumps = load_program(Path(path))
        execute(program, jumps, optimize=optimize)
    except BFError as error:
        print(f"BF_ERROR {error.error_class}: {error.detail}", file=sys.stderr)
        return error.status
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
