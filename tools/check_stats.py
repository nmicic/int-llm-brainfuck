#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Validate the optimized runner's stable statistics line."""

from __future__ import annotations

import argparse
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


PATTERN = re.compile(
    r"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    r"executed_opcodes=([0-9]+) max_cell=([0-9]+)\n"
)
TAPE_CELLS = 4_194_304


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stats", type=Path)
    args = parser.parse_args()
    try:
        text = args.stats.read_text(encoding="ascii")
        match = PATTERN.fullmatch(text)
        if match is None:
            raise ValueError("expected exactly one canonical BF_STATS line")
        elapsed = Decimal(match.group(1))
        opcodes = int(match.group(2))
        max_cell = int(match.group(3))
        if elapsed < 0:
            raise ValueError("elapsed time is negative")
        if opcodes <= 0:
            raise ValueError("opcode count is not positive")
        if not 0 <= max_cell < TAPE_CELLS:
            raise ValueError("maximum cell is outside the BF8 tape")
    except (OSError, UnicodeError, InvalidOperation, ValueError) as error:
        print(f"STATS_RESULT=FAIL: {error}")
        return 1
    print(
        f"elapsed_seconds={elapsed} executed_opcodes={opcodes} "
        f"max_cell={max_cell}"
    )
    print("STATS_RESULT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

