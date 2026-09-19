#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate the Phase 2 Brainfuck parameter-initialization diagnostic."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from bfgen import BrainfuckBuilder
from trainops import (
    PARAMETER_SEGMENTS,
    emit_parameter_init_record,
    emit_parameter_initialization,
    parameter_init_layout,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate(
    output: Path,
    map_path: Path | None,
    segments: tuple[tuple[int, int], ...] = PARAMETER_SEGMENTS,
) -> tuple[int, str]:
    parameter_count = sum(count for count, _ in segments)
    layout = parameter_init_layout(parameter_count)
    builder = BrainfuckBuilder(streaming=True)
    try:
        builder.move_to(layout.rng_state.start)
        for cell in range(layout.rng_state.start, layout.rng_state.end):
            builder.move_to(cell)
            builder.emit(",")
        emit_parameter_initialization(builder, layout, segments)
        emit_parameter_init_record(builder, layout)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(
            layout.tape.render_map(
                "Phase 2 parameter initialization tape map"
            ),
            encoding="utf-8",
        )
    return output.stat().st_size, sha256(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map", type=Path)
    arguments = parser.parse_args()
    size, digest = generate(arguments.output, arguments.map)
    print(f"generated={arguments.output} bytes={size}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
