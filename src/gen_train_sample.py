#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate the final-model post-training Brainfuck sampling diagnostic."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from bfgen import BrainfuckBuilder
from gen_train_full import FullTrainingLayout, full_training_layout
from train_sample import emit_training_samples


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def emit_program(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
) -> None:
    """Load generic final-model operands and emit all 20 runtime samples."""
    base = layout.update.backward.forward
    for region in (
        base.parameters,
        layout.tokenizer_seen,
        layout.tokenizer_config,
        layout.rng_state,
    ):
        for cell in range(region.start, region.end):
            builder.move_to(cell)
            builder.emit(",")
    builder.print_constant(b"BFSA", base.output_byte.start)
    emit_training_samples(builder, layout)


def generate(output: Path, map_path: Path | None) -> tuple[int, str]:
    layout = full_training_layout()
    builder = BrainfuckBuilder(direct_output=output)
    try:
        emit_program(builder, layout)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(
            layout.dataset.tape.render_map(
                "Phase 2 sampling diagnostic persistent-state tape map"
            )
            + "\n"
            + layout.update.backward.forward.tape.render_map(
                "Phase 2 sampling diagnostic model lifetime overlay"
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
