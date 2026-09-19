#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate exact integrated Phase 2 stop-after snapshot diagnostics."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool
from gen_train_full import (
    FullTrainingLayout,
    emit_full_initialization,
    emit_full_preprocessing,
    emit_training_steps,
    full_training_layout,
    training_transient_reset_region,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _emit_region(builder: BrainfuckBuilder, start: int, end: int) -> None:
    for cell in range(start, end):
        builder.move_to(cell)
        builder.emit(".")


def emit_stop_snapshot(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
) -> None:
    """Emit runtime post-step state in a compact independently checked order."""
    update = layout.update
    base = update.backward.forward
    builder.print_constant(b"BFSS", base.output_byte.start)
    for region in (
        layout.training_step,
        base.sequence_length,
        base.loss,
        layout.rng_state,
        update.constants["beta1_power"],
        update.constants["beta2_power"],
        update.constants["scheduled_learning_rate"],
        base.parameters,
        update.backward.gradients,
        update.moments,
        update.velocities,
    ):
        _emit_region(builder, region.start, region.end)


def render_map(layout: FullTrainingLayout, stop_after: int) -> str:
    dataset_map = layout.dataset.tape.render_map(
        f"Phase 2 stop-after {stop_after} persistent/preprocessing tape map"
    )
    initialization_map = layout.initialization.tape.render_map(
        f"Phase 2 stop-after {stop_after} initialization lifetime overlay"
    )
    training_map = layout.update.backward.forward.tape.render_map(
        f"Phase 2 stop-after {stop_after} training lifetime overlay"
    )
    initialization_high = max(
        region.end for region in layout.initialization.tape.regions
    )
    update_high = max(
        region.end for region in layout.update.backward.forward.tape.regions
    )
    transient_reset = training_transient_reset_region(layout)
    return (
        dataset_map
        + "\n"
        + initialization_map
        + "\n"
        + training_map
        + "\n# Lifetime overlays\n"
        + f"initialization_high_water_exclusive={initialization_high}\n"
        + f"training_high_water_exclusive={update_high}\n"
        + f"training_transient_reset_start={transient_reset.start}\n"
        + f"training_transient_reset_end_exclusive={transient_reset.end}\n"
        + f"selection_view_start={layout.selection.region.start}\n"
        + f"selection_view_end_exclusive={layout.selection.region.end}\n"
        + f"active_token_record_bytes={stop_after * 10}\n"
    )


def emit_program(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
    stop_after: int,
) -> None:
    """Emit the integrated stop-after diagnostic into any checked builder."""
    valid = emit_full_preprocessing(builder, layout, stop_after)
    scratch = layout.dataset.fixed_scratch
    operations = BFOperations(
        builder, LinearScratchPool(scratch.start, scratch.length)
    )
    operations.is_zero(valid, layout.preprocess.invalid.start)

    def emit_invalid(program: BrainfuckBuilder) -> None:
        program.print_constant(
            b"DATASET_ERROR\n", layout.dataset.output_byte.start
        )
        program.move_to(layout.preprocess.invalid.start)

    builder.if_nonzero_once(layout.preprocess.invalid.start, emit_invalid)

    def emit_valid(program: BrainfuckBuilder) -> None:
        emit_full_initialization(program, layout)
        emit_training_steps(
            program,
            layout,
            stop_after,
            emit_loss_records=False,
        )
        emit_stop_snapshot(program, layout)
        program.move_to(valid)

    builder.if_nonzero_once(valid, emit_valid)


def generate(
    output: Path,
    map_path: Path | None,
    stop_after: int,
) -> tuple[int, str]:
    layout = full_training_layout()
    layout.records_for_steps(stop_after)
    builder = BrainfuckBuilder(direct_output=output)
    try:
        emit_program(builder, layout, stop_after)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(render_map(layout, stop_after), encoding="utf-8")
    return output.stat().st_size, sha256(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--stop-after", required=True, type=int)
    arguments = parser.parse_args()
    size, digest = generate(
        arguments.output,
        arguments.map,
        arguments.stop_after,
    )
    print(f"generated={arguments.output} bytes={size}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
