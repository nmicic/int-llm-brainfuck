#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate the canonical complete Phase 2 Brainfuck trainer."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool
from gen_train_forward import region_words
from gen_train_full import (
    TRAINING_STEPS,
    FullTrainingLayout,
    emit_full_initialization,
    emit_full_preprocessing,
    emit_training_transient_reset,
    emit_training_steps,
    full_training_layout,
    training_transient_reset_region,
)
from train_export import ExportWorkspace, TrainingExportOperations
from train_sample import emit_training_samples
from train_stream import (
    F12_CHECKPOINT_RECORD,
    POST_CHECKPOINT_PREAMBLE,
    TRAINING_PREAMBLE,
    WIDE_CHECKPOINT_RECORD,
    emit_checkpoint_header,
    emit_constant_transcript_record,
    emit_stream_end,
    emit_stream_magic,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_workspace(layout: FullTrainingLayout) -> ExportWorkspace:
    """Reuse the dead post-training Adam traveling workspace for F12 export."""
    adam = layout.update.adam
    return ExportWorkspace(
        adam.controls,
        adam.scratch,
        adam.max_count,
        adam.lane_count,
    )


def emit_training_checkpoints(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
) -> None:
    """Frame and emit the wide and F12 images before sampling mutates RNG."""
    base = layout.update.backward.forward
    scratch = base.tape.by_name("arith_scratch")
    operations = BFOperations(
        builder, LinearScratchPool(scratch.start, scratch.length)
    )
    exporter = TrainingExportOperations(builder, operations)
    parameters = region_words(base.parameters)
    rng_state = list(range(layout.rng_state.start, layout.rng_state.end))
    record_length = list(
        range(layout.record_length.start, layout.record_length.end)
    )
    workspace = export_workspace(layout)
    anchor = builder.pointer

    emit_checkpoint_header(
        builder,
        operations,
        WIDE_CHECKPOINT_RECORD,
        record_length,
        base.output_byte.start,
    )
    exporter.emit_payload(
        parameters,
        layout.tokenizer_seen,
        rng_state,
        base.output_byte.start,
        f12=False,
    )
    emit_checkpoint_header(
        builder,
        operations,
        F12_CHECKPOINT_RECORD,
        record_length,
        base.output_byte.start,
    )
    exporter.emit_payload(
        parameters,
        layout.tokenizer_seen,
        rng_state,
        base.output_byte.start,
        f12=True,
        workspace=workspace,
    )
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("checkpoint stream changed its anchor")


def emit_program(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
) -> None:
    """Emit the complete valid-input and dataset-error control paths."""
    valid = emit_full_preprocessing(builder, layout, TRAINING_STEPS)
    dataset_scratch = layout.dataset.fixed_scratch
    dataset_operations = BFOperations(
        builder,
        LinearScratchPool(dataset_scratch.start, dataset_scratch.length),
    )
    dataset_operations.is_zero(valid, layout.preprocess.invalid.start)

    def emit_invalid(program: BrainfuckBuilder) -> None:
        program.print_constant(
            b"DATASET_ERROR\n", layout.dataset.output_byte.start
        )
        program.move_to(layout.preprocess.invalid.start)

    builder.if_nonzero_once(layout.preprocess.invalid.start, emit_invalid)

    def emit_valid(program: BrainfuckBuilder) -> None:
        base = layout.update.backward.forward
        scratch = base.tape.by_name("arith_scratch")
        operations = BFOperations(
            program, LinearScratchPool(scratch.start, scratch.length)
        )
        record_length = list(
            range(layout.record_length.start, layout.record_length.end)
        )
        emit_full_initialization(program, layout)
        emit_stream_magic(program, base.output_byte.start)
        emit_constant_transcript_record(
            program,
            operations,
            TRAINING_PREAMBLE,
            record_length,
            base.output_byte.start,
        )
        emit_training_steps(
            program,
            layout,
            TRAINING_STEPS,
            emit_loss_records=True,
        )
        # Only parameters and persistent tokenizer/RNG records survive this
        # boundary.  Reset the dead forward/backward/Adam overlay so export
        # and sampling do not depend on residue from the final training step.
        emit_training_transient_reset(program, layout)
        emit_training_checkpoints(program, layout)
        emit_constant_transcript_record(
            program,
            operations,
            POST_CHECKPOINT_PREAMBLE,
            record_length,
            base.output_byte.start,
        )
        emit_training_samples(program, layout)
        emit_stream_end(program, base.output_byte.start)
        program.move_to(valid)

    builder.if_nonzero_once(valid, emit_valid)


def render_map(layout: FullTrainingLayout) -> str:
    """Describe physical allocation and every cross-phase lifetime overlay."""
    initialization_high = max(
        region.end for region in layout.initialization.tape.regions
    )
    training_high = max(
        region.end
        for region in layout.update.backward.forward.tape.regions
    )
    workspace = export_workspace(layout)
    transient_reset = training_transient_reset_region(layout)
    return (
        layout.dataset.tape.render_map(
            "Phase 2 complete trainer persistent/preprocessing tape map"
        )
        + "\n"
        + layout.initialization.tape.render_map(
            "Phase 2 complete trainer initialization lifetime overlay"
        )
        + "\n"
        + layout.update.backward.forward.tape.render_map(
            "Phase 2 complete trainer training/sampling lifetime overlay"
        )
        + "\n# Lifetime overlays\n"
        + f"initialization_high_water_exclusive={initialization_high}\n"
        + f"training_high_water_exclusive={training_high}\n"
        + f"training_transient_reset_start={transient_reset.start}\n"
        + f"training_transient_reset_end_exclusive={transient_reset.end}\n"
        + f"selection_view_start={layout.selection.region.start}\n"
        + f"selection_view_end_exclusive={layout.selection.region.end}\n"
        + f"export_controls_view_start={workspace.controls.start}\n"
        + f"export_controls_view_end_exclusive={workspace.controls.end}\n"
        + f"export_scratch_view_start={workspace.scratch.start}\n"
        + f"export_scratch_view_end_exclusive={workspace.scratch.end}\n"
        + f"active_token_record_bytes={TRAINING_STEPS * 10}\n"
    )


def generate(
    output: Path,
    map_path: Path | None,
) -> tuple[int, str]:
    layout = full_training_layout()
    builder = BrainfuckBuilder(direct_output=output)
    try:
        emit_program(builder, layout)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(render_map(layout), encoding="utf-8")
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
