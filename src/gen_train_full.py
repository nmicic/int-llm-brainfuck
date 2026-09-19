#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Layout and shared assembly helpers for the complete Phase 2 trainer."""

from __future__ import annotations

from dataclasses import dataclass

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool
from gen_train import (
    DATASET_BYTES,
    DATASET_DOCUMENTS,
    DatasetLayout,
    dataset_layout,
    emit_dataset_load,
    emit_document_shuffle,
    emit_tokenizer,
)
from gen_train_update import (
    TrainingUpdateLayout,
    emit_adam_initial_state,
    emit_adam_update_step,
    training_update_layout,
)
from gen_train_backward import emit_whole_sequence_backward
from gen_train_forward import emit_whole_sequence_forward
from layout import Region, TAPE_CELLS
from train_preprocess import (
    PreprocessWorkspace,
    TOKEN_RECORD_BYTES,
    emit_pop_record,
    emit_preprocess_records,
)
from train_select import SELECT_LANES, SelectionWorkspace
from train_stream import emit_loss_record
from trainops import (
    PARAMETER_COUNT,
    PARAMETER_SEGMENTS,
    ParameterInitLayout,
    emit_parameter_initialization,
    parameter_init_layout,
)


TRAINING_STEPS = 5_000
TRAINER_ADAM_BLOCK_WORDS = 512


@dataclass(frozen=True)
class FullTrainingLayout:
    """Lifetime-overlaid preprocessing, initialization, and model layouts."""

    dataset: DatasetLayout
    initialization: ParameterInitLayout
    update: TrainingUpdateLayout
    selection: SelectionWorkspace
    token_records: Region
    tokenizer_seen: Region
    tokenizer_config: Region
    rng_state: Region
    math_pi: Region
    preprocess: PreprocessWorkspace
    training_step: Region
    record_length: Region
    step_length: Region
    step_digits: Region
    loss_length: Region
    loss_text: Region
    sample_index: Region
    sample_name_length: Region
    sample_name: Region
    sample_index_length: Region
    sample_index_digits: Region

    @property
    def persistent_start(self) -> int:
        return self.token_records.start

    @property
    def high_water(self) -> int:
        return max(region.end for region in self.dataset.tape.regions)

    def records_for_steps(self, steps: int) -> Region:
        if not 1 <= steps <= TRAINING_STEPS:
            raise ValueError("trainer stop-after must be in 1..5000")
        return Region(
            f"training_token_records_{steps}",
            self.token_records.start,
            steps * TOKEN_RECORD_BYTES,
            "positions u8 plus nine token ids",
            f"stop-after {steps} and training",
        )


def _high(regions: list[Region]) -> int:
    return max((region.end for region in regions), default=0)


def full_training_layout() -> FullTrainingLayout:
    """Fit every cross-phase persistent byte under the fixed BF8 ceiling."""
    dataset = dataset_layout(
        DATASET_BYTES,
        DATASET_DOCUMENTS,
        tokenizer=True,
    )
    if dataset.document_order is None or dataset.tokenizer_seen is None:
        raise AssertionError("complete dataset layout lacks preprocessing state")
    if dataset.tokenizer_config is None:
        raise AssertionError("complete dataset layout lacks tokenizer config")
    initialization = parameter_init_layout(PARAMETER_COUNT)
    update = training_update_layout(
        adam_block_words=TRAINER_ADAM_BLOCK_WORDS
    )

    tape = dataset.tape
    token_records = tape.allocate(
        "persistent_training_token_records",
        TRAINING_STEPS * TOKEN_RECORD_BYTES,
        "5000 reversed ten-byte token records",
        "preprocessing through training",
        alignment=8,
    )
    tokenizer_seen = tape.allocate(
        "persistent_tokenizer_seen",
        256,
        "runtime sorted-tokenizer presence bytes",
        "checkpoint export and sampling",
    )
    tokenizer_config = tape.allocate(
        "persistent_tokenizer_config",
        4,
        "u16 count and u16 vocab size",
        "training and checkpoint export",
    )
    rng_state = tape.allocate(
        "persistent_rng_state",
        8,
        "u64 xorshift64 state",
        "initialization through sampling",
        alignment=8,
    )
    math_pi = tape.allocate(
        "persistent_math_pi",
        8,
        "runtime Machin-formula Q16.48 pi",
        "math initialization through training",
        alignment=8,
    )
    selected = tape.allocate(
        "preprocess_selected", 1, "boolean", "preprocessing"
    )
    positions = tape.allocate(
        "preprocess_positions", 1, "u8", "preprocessing"
    )
    tokens = tape.allocate(
        "preprocess_tokens", 9, "token ids", "preprocessing"
    )
    remaining = tape.allocate(
        "preprocess_remaining", 2, "u16", "preprocessing"
    )
    following = tape.allocate(
        "preprocess_following", 2, "u16", "preprocessing"
    )
    one = tape.allocate("preprocess_one", 2, "u16", "preprocessing")
    run = Region(
        "preprocess_run_lifetime_view",
        dataset.invalid.start,
        1,
        "boolean",
        "preprocessing after the dataset-valid branch begins",
    )
    invalid = tape.allocate(
        "preprocess_invalid",
        1,
        "boolean",
        "preprocessing and integrated dataset gate",
    )
    all_valid = tape.allocate(
        "preprocess_all_valid", 1, "boolean", "preprocessing"
    )
    preprocess = PreprocessWorkspace(
        selected,
        positions,
        tokens,
        remaining,
        following,
        one,
        run,
        invalid,
        all_valid,
    )
    training_step = Region(
        "training_step_lifetime_view",
        update.constants["schedule_step"].start,
        update.constants["schedule_step"].length,
        "u64",
        "Adam schedule and training transcript",
    )
    record_length = tape.allocate(
        "bft1_record_length", 4, "u32", "training output"
    )
    step_length = tape.allocate(
        "training_step_length", 1, "u8", "training output"
    )
    step_digits = tape.allocate(
        "training_step_digits", 20, "ASCII", "training output"
    )
    loss_length = tape.allocate(
        "training_loss_length", 1, "u8", "training output"
    )
    loss_text = tape.allocate(
        "training_loss_text", 11, "ASCII", "training output"
    )
    sample_index = tape.allocate(
        "sample_index", 8, "u64", "post-training sampling", alignment=8
    )
    sample_name_length = tape.allocate(
        "sample_name_length", 1, "u8", "post-training sampling"
    )
    sample_name = tape.allocate(
        "sample_name", 8, "runtime bytes", "post-training sampling"
    )
    sample_index_length = tape.allocate(
        "sample_index_length", 1, "u8", "post-training sampling"
    )
    sample_index_digits = tape.allocate(
        "sample_index_digits", 20, "ASCII", "post-training sampling"
    )
    tape.validate()

    selection_length = SELECT_LANES * (DATASET_BYTES + 1)
    selection_region = Region(
        "selection_workspace_lifetime_view",
        dataset.traveling.start,
        selection_length,
        "sixteen byte-traveling lanes",
        "after shuffle/tokenizer, during preprocessing",
    )
    selection = SelectionWorkspace(selection_region, DATASET_BYTES)
    selection.validate()
    if selection_region.end > dataset.traveling.end:
        raise AssertionError("selection view exceeds preprocessing union")
    if run.start != dataset.invalid.start:
        raise AssertionError("preprocessing run view moved off dataset scratch")
    if invalid.start == dataset.output_byte.start:
        raise AssertionError("preprocessing invalid flag overlaps output byte")
    if (
        training_step.start != update.constants["schedule_step"].start
        or training_step.length != 8
    ):
        raise AssertionError("training step view moved off Adam schedule state")
    lower_high = max(
        _high(initialization.tape.regions),
        _high(update.backward.forward.tape.regions),
    )
    if lower_high > token_records.start:
        raise AssertionError("persistent trainer state overlaps model state")
    if _high(tape.regions) > TAPE_CELLS:
        raise AssertionError("complete trainer exceeds BF8 tape")

    return FullTrainingLayout(
        dataset,
        initialization,
        update,
        selection,
        token_records,
        tokenizer_seen,
        tokenizer_config,
        rng_state,
        math_pi,
        preprocess,
        training_step,
        record_length,
        step_length,
        step_digits,
        loss_length,
        loss_text,
        sample_index,
        sample_name_length,
        sample_name,
        sample_index_length,
        sample_index_digits,
    )


def emit_transfer_initialized_parameters(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
) -> None:
    """Move initialized parameters down into the compact training layout."""
    source = layout.initialization.parameters
    destination = layout.update.backward.forward.parameters
    if source.length != destination.length:
        raise ValueError("parameter transfer geometry differs")
    if not destination.start < source.start < destination.end < source.end:
        raise ValueError("parameter transfer no longer has safe overlap order")
    anchor = builder.pointer
    builder.move_to(source.start)
    for offset in range(source.length):
        builder.move_byte(source.start + offset, destination.start + offset)
        if offset + 1 < source.length:
            builder.move_to(source.start + offset + 1)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("parameter transfer changed its generation anchor")


def emit_full_preprocessing(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
    stop_after: int,
) -> int:
    """Decode, shuffle, tokenize, and queue the requested pinned documents."""
    records = layout.records_for_steps(stop_after)
    dataset = layout.dataset
    if dataset.document_order is None or dataset.tokenizer_seen is None:
        raise AssertionError("complete preprocessing regions are absent")
    if dataset.tokenizer_config is None:
        raise AssertionError("complete tokenizer config is absent")
    anchor = builder.pointer
    operations = BFOperations(
        builder,
        LinearScratchPool(
            dataset.fixed_scratch.start, dataset.fixed_scratch.length
        ),
    )
    builder.move_to(dataset.fixed_scratch.start)
    operations.fp_compute_pi(
        list(range(layout.math_pi.start, layout.math_pi.end))
    )
    builder.move_to(anchor)
    builder.set_byte(layout.preprocess.all_valid.start, 0)
    document_count, final_line_has_non_cr = emit_dataset_load(
        builder, dataset, DATASET_BYTES
    )
    with operations.scratch() as active_cell:
        active = active_cell[0]
        operations.nonzero(final_line_has_non_cr, active)

        def accept_final(program: BrainfuckBuilder) -> None:
            operations.increment_word(document_count)

        builder.if_nonzero_once(active, accept_final)
    with operations.scratch(2) as expected:
        operations.set_word(expected, DATASET_DOCUMENTS)
        operations.word_equal(document_count, expected, dataset.valid.start)
    operations.is_zero(dataset.valid.start, dataset.invalid.start)

    def preprocess_valid(program: BrainfuckBuilder) -> None:
        shuffle_rng = emit_document_shuffle(
            program, dataset, DATASET_DOCUMENTS
        )
        operations.copy_word(
            shuffle_rng,
            list(range(layout.rng_state.start, layout.rng_state.end)),
        )
        emit_tokenizer(program, dataset, DATASET_BYTES)
        for offset in range(dataset.tokenizer_seen.length):
            operations.copy_byte(
                dataset.tokenizer_seen.start + offset,
                layout.tokenizer_seen.start + offset,
            )
        operations.copy_word(
            list(
                range(
                    dataset.tokenizer_config.start,
                    dataset.tokenizer_config.end,
                )
            ),
            list(
                range(
                    layout.tokenizer_config.start,
                    layout.tokenizer_config.end,
                )
            ),
        )
        emit_preprocess_records(
            program,
            operations,
            dataset.raw,
            dataset.document_order,
            dataset.tokenizer_seen,
            dataset.tokenizer_config.start,
            records,
            layout.selection,
            layout.preprocess,
            stop_after,
        )
        program.move_to(dataset.valid.start)

    builder.if_nonzero_once(dataset.valid.start, preprocess_valid)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("full preprocessing changed its generation anchor")
    return layout.preprocess.all_valid.start


def _clear_region(builder: BrainfuckBuilder, region: Region) -> None:
    anchor = builder.pointer
    builder.move_to(region.start)
    for offset, cell in enumerate(range(region.start, region.end)):
        builder.clear_here()
        if offset + 1 < region.length:
            builder.move_to(cell + 1)
    builder.move_to(anchor)


def training_transient_reset_region(layout: FullTrainingLayout) -> Region:
    """Return the nonparameter training workspace reset at phase handoffs."""
    training = layout.update.backward.forward
    start = training.parameters.end
    end = max(region.end for region in training.tape.regions)
    if not 0 <= start < end <= layout.persistent_start:
        raise AssertionError("training transient reset view is out of bounds")
    return Region(
        "training_transient_reset_lifetime_view",
        start,
        end - start,
        "zero-initialized training and optimizer workspace",
        "initialization/training and training/export phase handoffs",
    )


def emit_training_transient_reset(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
) -> None:
    """Clear dead initialization or training state without touching outputs."""
    _clear_region(builder, training_transient_reset_region(layout))


def emit_full_initialization(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
) -> None:
    """Initialize parameters, optimizer zeros, constants, and step zero."""
    anchor = builder.pointer
    initialization = layout.initialization
    builder.move_to(initialization.run.start)
    operations = BFOperations(
        builder,
        LinearScratchPool(
            initialization.fixed_scratch.start,
            initialization.fixed_scratch.length,
        ),
    )
    operations.copy_word(
        list(range(layout.rng_state.start, layout.rng_state.end)),
        list(
            range(
                initialization.rng_state.start,
                initialization.rng_state.end,
            )
        ),
    )
    emit_parameter_initialization(
        builder, initialization, PARAMETER_SEGMENTS
    )
    operations.copy_word(
        list(
            range(
                initialization.rng_state.start,
                initialization.rng_state.end,
            )
        ),
        list(range(layout.rng_state.start, layout.rng_state.end)),
    )
    emit_transfer_initialized_parameters(builder, layout)
    # Indexed parameter initialization deliberately leaves traveling state in
    # its dead workspace.  That lifetime overlays forward/backward/Adam cells,
    # whose generated traveling loops require the C oracle's zero-initialized
    # starting state.  Preserve the transferred parameters below this view and
    # persistent RNG/pi/token records above it, then reset the entire overlap.
    emit_training_transient_reset(builder, layout)
    emit_adam_initial_state(builder, layout.update)
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("full initialization changed its generation anchor")


def emit_training_steps(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
    stop_after: int,
    *,
    emit_loss_records: bool,
) -> None:
    """Run one fixed generated forward/backward/Adam body repeatedly."""
    records = layout.records_for_steps(stop_after)
    base = layout.update.backward.forward
    scratch = base.tape.by_name("arith_scratch")
    operations = BFOperations(
        builder, LinearScratchPool(scratch.start, scratch.length)
    )
    remaining = list(
        range(
            layout.preprocess.remaining.start,
            layout.preprocess.remaining.end,
        )
    )
    following = list(
        range(
            layout.preprocess.following.start,
            layout.preprocess.following.end,
        )
    )
    one = list(
        range(layout.preprocess.one.start, layout.preprocess.one.end)
    )
    step = list(range(layout.training_step.start, layout.training_step.end))
    loss = list(range(base.loss.start, base.loss.end))
    anchor = builder.pointer
    run = base.valid.start
    builder.move_to(remaining[0])
    operations.set_word(remaining, stop_after)
    operations.set_word(one, 1)
    builder.set_byte(run, 1)
    builder.move_to(run)
    builder.emit("[")
    builder.clear_here()
    emit_pop_record(
        builder,
        records,
        base.sequence_length.start,
        base.tokens,
    )
    emit_whole_sequence_forward(builder, base)
    emit_whole_sequence_backward(builder, layout.update.backward)
    emit_adam_update_step(
        builder,
        layout.update,
        step,
        list(range(layout.math_pi.start, layout.math_pi.end)),
    )
    operations.increment_word(step)
    if emit_loss_records:
        emit_loss_record(
            builder,
            operations,
            step,
            loss,
            base.output_byte.start,
            layout.step_length.start,
            list(range(layout.step_digits.start, layout.step_digits.end)),
            layout.loss_length.start,
            list(range(layout.loss_text.start, layout.loss_text.end)),
            list(range(layout.record_length.start, layout.record_length.end)),
        )
    builder.move_to(remaining[0])
    operations.word_sub(remaining, one, following)
    operations.copy_word(following, remaining)
    operations.word_nonzero(remaining, run)
    builder.move_to(run)
    builder.emit("]")
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("training loop changed its generation anchor")
