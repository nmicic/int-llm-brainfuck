#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate the fixed-size Phase 2 Brainfuck primitive harness."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool


OPERATIONS = {
    24: "safe_log",
    25: "sqrt_fast",
    26: "sincos",
    27: "gaussian",
    28: "shuffle8",
    29: "loss_text",
    30: "round_f12",
    31: "compute_pi",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate(output: Path) -> None:
    builder = BrainfuckBuilder(streaming=True)
    try:
        operation = 0
        operand_a = list(range(16, 24))
        operand_b = list(range(24, 32))
        operand_c = list(range(32, 40))
        operand_d = list(range(40, 48))
        result = list(range(64, 96))
        runtime_pi = list(range(96, 104))
        match = 112
        pool = LinearScratchPool(128, 65_536)
        ops = BFOperations(builder, pool)

        ops.fp_compute_pi(runtime_pi)
        builder.move_to(operation)
        builder.emit(",[")
        for operation_id, name in OPERATIONS.items():
            ops.byte_equal_constant(operation, operation_id, match)

            def execute(
                program: BrainfuckBuilder,
                selected: str = name,
            ) -> None:
                anchor = program.pointer
                for cell in (
                    *operand_a,
                    *operand_b,
                    *operand_c,
                    *operand_d,
                ):
                    program.move_to(cell)
                    program.emit(",")
                program.move_to(anchor)
                ops.clear_word(result)
                if selected == "safe_log":
                    ops.fp_safe_log(operand_a, result[:8])
                elif selected == "sqrt_fast":
                    ops.fp_sqrt_fast(operand_a, result[:8])
                elif selected == "sincos":
                    ops.fp_sincos(
                        operand_a,
                        result[:8],
                        result[8:16],
                        runtime_pi,
                    )
                elif selected == "gaussian":
                    ops.fp_gaussian(
                        operand_a, operand_b, operand_c, result[8:16]
                    )
                    ops.copy_word(operand_a, result[:8])
                elif selected == "shuffle8":
                    ops.shuffle_bytes(operand_a, operand_b[0], result[8:16])
                    ops.copy_word(operand_a, result[:8])
                    ops.copy_byte(operand_b[0], result[16])
                elif selected == "loss_text":
                    ops.format_loss4(operand_a, result[0], result[1:])
                elif selected == "round_f12":
                    ops.round_f12_export(operand_a, result[:8], result[8])
                elif selected == "compute_pi":
                    ops.fp_compute_pi(result[:8])
                else:  # pragma: no cover
                    raise AssertionError(selected)
                for cell in result:
                    program.move_to(cell)
                    program.emit(".")
                program.move_to(anchor)

            builder.if_nonzero_once(match, execute)
        builder.move_to(operation)
        builder.clear_here()
        builder.emit(",]")
        builder.write(output)
    finally:
        builder.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    generate(arguments.output)
    print(f"generated={arguments.output} bytes={arguments.output.stat().st_size}")
    print(f"sha256={sha256(arguments.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
