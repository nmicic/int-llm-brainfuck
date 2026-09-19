#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate the streaming binary primitive protocol harness."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool


OPERATIONS = {
    1: ("add64", 8),
    2: ("sub64", 8),
    3: ("neg64", 8),
    4: ("eq64", 1),
    5: ("ult64", 1),
    6: ("slt64", 1),
    7: ("lsh64", 8),
    8: ("lsr64", 8),
    9: ("asr64", 8),
    10: ("clz64", 1),
    11: ("xor64", 8),
    12: ("xorshift64", 8),
    13: ("smul64", 16),
    14: ("packed_mul", 8),
    15: ("fp_mul", 8),
    16: ("fp_div", 8),
    17: ("inv_sqrt", 8),
    18: ("safe_exp", 8),
    19: ("fnv_step", 8),
    20: ("rng_uniform", 16),
    21: ("decimal_u64", 21),
    22: ("hex_u64", 16),
    23: ("expand_f12", 8),
}


def generate() -> bytes:
    builder = BrainfuckBuilder()
    op_id = 0
    operand_a = list(range(16, 24))
    operand_b = list(range(24, 32))
    result = list(range(32, 64))
    match = 80
    pool = LinearScratchPool(128, 16_384)
    ops = BFOperations(builder, pool)

    builder.move_to(op_id)
    builder.emit(",[")
    for operation_id, (name, output_size) in OPERATIONS.items():
        ops.byte_equal_constant(op_id, operation_id, match)

        def execute(program: BrainfuckBuilder, op: str = name, size: int = output_size) -> None:
            anchor = program.pointer
            for cell in (*operand_a, *operand_b):
                program.move_to(cell)
                program.emit(",")
            program.move_to(anchor)
            if op == "add64":
                ops.word_add(operand_a, operand_b, result[:8])
            elif op == "sub64":
                ops.word_sub(operand_a, operand_b, result[:8])
            elif op == "neg64":
                ops.word_negate(operand_a, result[:8])
            elif op == "eq64":
                ops.word_equal(operand_a, operand_b, result[0])
            elif op == "ult64":
                ops.unsigned_less(operand_a, operand_b, result[0])
            elif op == "slt64":
                ops.signed_less(operand_a, operand_b, result[0])
            elif op == "lsh64":
                ops.shift_left(operand_a, operand_b[0], result[:8])
            elif op == "lsr64":
                ops.shift_right(
                    operand_a, operand_b[0], result[:8], arithmetic=False
                )
            elif op == "asr64":
                ops.shift_right(
                    operand_a, operand_b[0], result[:8], arithmetic=True
                )
            elif op == "clz64":
                ops.clz(operand_a, result[0])
            elif op == "xor64":
                ops.word_xor(operand_a, operand_b, result[:8])
            elif op == "xorshift64":
                ops.xorshift64(operand_a, result[:8])
            elif op == "smul64":
                ops.signed_multiply(operand_a, operand_b, result[:16])
            elif op == "packed_mul":
                ops.packed_mul(operand_a, operand_b[:2], result[:8])
            elif op == "fp_mul":
                ops.fp_mul(operand_a, operand_b, result[:8])
            elif op == "fp_div":
                ops.fp_div(operand_a, operand_b, result[:8])
            elif op == "inv_sqrt":
                ops.fp_inv_sqrt(operand_a, result[:8])
            elif op == "safe_exp":
                ops.fp_safe_exp(operand_a, result[:8])
            elif op == "fnv_step":
                ops.copy_word(operand_a, result[:8])
                ops.fnv1a_step(result[:8], operand_b[0])
            elif op == "rng_uniform":
                ops.copy_word(operand_a, result[:8])
                ops.rng_uniform(result[:8], result[8:16])
            elif op == "decimal_u64":
                ops.format_unsigned_decimal(operand_a, result[0], result[1:21])
            elif op == "hex_u64":
                ops.format_hex16(operand_a, result[:16])
            elif op == "expand_f12":
                ops.expand_f12(operand_a[:2], result[:8])
            else:  # pragma: no cover
                raise AssertionError(op)
            for cell in result[:size]:
                program.move_to(cell)
                program.emit(".")
            program.move_to(anchor)

        builder.if_nonzero_once(match, execute)
    builder.move_to(op_id)
    builder.clear_here()
    builder.emit(",]")
    return builder.render()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    source = generate()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_bytes(source)
    print(f"generated={arguments.output} bytes={len(source)}")
    print(f"sha256={hashlib.sha256(source).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
