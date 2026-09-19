#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Wide-Q16.48 post-training inference and sampling for Phase 2."""

from __future__ import annotations

from typing import TYPE_CHECKING

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool
from gen_train_forward import (
    BLOCK_SIZE,
    MLP_DIM,
    N_EMBD,
    RMS_LANES,
    VECTOR_LANES,
    VOCAB_SIZE,
    TrainingForwardLayout,
    current_words,
    parameter_words,
    region_words,
    saved_words,
)
from layout import Region
from modelops import ModelOperations
from train_forward import TrainingForwardOperations
from train_stream import emit_sample_record


if TYPE_CHECKING:
    from gen_train_full import FullTrainingLayout


SAMPLE_COUNT = 20


def _clear_region(builder: BrainfuckBuilder, region: Region) -> None:
    """Clear one bounded runtime region and restore the generation anchor."""
    anchor = builder.pointer
    for cell in range(region.start, region.end):
        builder.move_to(cell)
        builder.clear_here()
    builder.move_to(anchor)


def emit_wide_inference_position(
    builder: BrainfuckBuilder,
    layout: TrainingForwardLayout,
) -> None:
    """Match one call to the C oracle's wide-weight inference forward pass."""
    training = TrainingForwardOperations(builder, layout.tape)
    model = ModelOperations(builder, layout.tape)
    parameters = parameter_words(layout)
    token_embedding = region_words(layout.token_embedding)
    position_embedding = region_words(layout.position_embedding)
    linear_output32 = region_words(layout.linear_output32)
    logits = region_words(layout.logits)
    anchor = builder.pointer

    training.select_row(
        layout.token.start,
        parameters["wte"],
        VOCAB_SIZE,
        N_EMBD,
        token_embedding,
    )
    training.select_row(
        layout.position.start,
        parameters["wpe"],
        BLOCK_SIZE,
        N_EMBD,
        position_embedding,
    )
    embedding = current_words(layout, "emb")
    x_in = current_words(layout, "x_in")
    model.vector_add32(
        token_embedding,
        position_embedding,
        embedding,
        layout.rms_controls,
        layout.rms_lanes,
        N_EMBD * 8 + 8,
        RMS_LANES,
    )
    model.rmsnorm(
        embedding,
        x_in,
        layout.rms_controls,
        layout.rms_lanes,
        N_EMBD * 8 + 8,
        RMS_LANES,
    )

    xn_attn = current_words(layout, "xn_attn")
    model.rmsnorm(
        x_in,
        xn_attn,
        layout.rms_controls,
        layout.rms_lanes,
        N_EMBD * 8 + 8,
        RMS_LANES,
    )
    for tensor_name, output_name in (
        ("layers.0.attn_wq", "q"),
        ("layers.0.attn_wk", "k"),
        ("layers.0.attn_wv", "v"),
    ):
        training.wide_linear(
            xn_attn,
            parameters[tensor_name],
            N_EMBD,
            N_EMBD,
            current_words(layout, output_name),
            layout.wide32,
        )
    training.store_row(
        layout.position.start,
        current_words(layout, "k"),
        BLOCK_SIZE,
        saved_words(layout, "k"),
    )
    training.store_row(
        layout.position.start,
        current_words(layout, "v"),
        BLOCK_SIZE,
        saved_words(layout, "v"),
    )

    attention_output = current_words(layout, "attn_out")
    model.attention_dynamic(
        layout.position.start,
        current_words(layout, "q"),
        saved_words(layout, "k"),
        saved_words(layout, "v"),
        attention_output,
        layout.dynamic_attention,
    )
    training.wide_linear(
        attention_output,
        parameters["layers.0.attn_wo"],
        N_EMBD,
        N_EMBD,
        linear_output32,
        layout.wide32,
    )
    x_mid = current_words(layout, "x_mid")
    model.vector_add32(
        linear_output32,
        x_in,
        x_mid,
        layout.rms_controls,
        layout.rms_lanes,
        N_EMBD * 8 + 8,
        RMS_LANES,
    )

    xn_mlp = current_words(layout, "xn_mlp")
    model.rmsnorm(
        x_mid,
        xn_mlp,
        layout.rms_controls,
        layout.rms_lanes,
        N_EMBD * 8 + 8,
        RMS_LANES,
    )
    mlp = current_words(layout, "mlp_post")
    training.wide_linear(
        xn_mlp,
        parameters["layers.0.mlp_fc1"],
        MLP_DIM,
        N_EMBD,
        mlp,
        layout.wide32,
    )
    model.relu_in_place(
        mlp,
        layout.relu_controls,
        layout.relu_lanes,
        MLP_DIM * 8 + 8,
        VECTOR_LANES,
    )
    training.wide_linear(
        mlp,
        parameters["layers.0.mlp_fc2"],
        N_EMBD,
        MLP_DIM,
        linear_output32,
        layout.wide128,
    )
    x_out = current_words(layout, "x_out")
    model.vector_add32(
        linear_output32,
        x_mid,
        x_out,
        layout.rms_controls,
        layout.rms_lanes,
        N_EMBD * 8 + 8,
        RMS_LANES,
    )
    training.wide_linear(
        x_out,
        parameters["lm_head"],
        VOCAB_SIZE,
        N_EMBD,
        logits,
        layout.wide32,
    )
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("wide inference position changed its anchor")


def emit_token_id_to_character(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    token_id: int,
    tokenizer_seen: Region,
    output: int,
) -> None:
    """Invert the sorted runtime tokenizer presence table inside Brainfuck."""
    if tokenizer_seen.length != 256:
        raise ValueError("tokenizer presence map must have 256 bytes")
    anchor = builder.pointer
    with operations.scratch(3) as cells:
        candidate_id, present, equal = cells
        builder.set_byte(candidate_id, 0)
        builder.set_byte(output, 0)
        for candidate in range(1, 256):
            operations.nonzero(tokenizer_seen.start + candidate, present)

            def consider(
                program: BrainfuckBuilder,
                value: int = candidate,
            ) -> None:
                operations.word_equal([token_id], [candidate_id], equal)

                def select(inner: BrainfuckBuilder) -> None:
                    inner.set_byte(output, value)
                    inner.move_to(equal)

                program.if_nonzero_once(equal, select)
                program.move_to(candidate_id)
                program.emit("+")
                program.move_to(present)

            builder.if_nonzero_once(present, consider)
    builder.move_to(anchor)


def _append_sample_character(
    builder: BrainfuckBuilder,
    operations: BFOperations,
    character: int,
    length: int,
    name: Region,
) -> None:
    if name.length != BLOCK_SIZE:
        raise ValueError("sample name buffer must contain eight bytes")
    anchor = builder.pointer
    with operations.scratch() as cells:
        match = cells[0]
        for offset in range(BLOCK_SIZE):
            operations.byte_equal_constant(length, offset, match)

            def store(
                program: BrainfuckBuilder,
                destination: int = name.start + offset,
            ) -> None:
                operations.copy_byte(character, destination)
                program.move_to(match)

            builder.if_nonzero_once(match, store)
    builder.move_to(length)
    builder.emit("+")
    builder.move_to(anchor)


def emit_one_training_sample(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
) -> None:
    """Generate one post-training name and clear the reused KV cache."""
    base = layout.update.backward.forward
    operations = BFOperations(
        builder,
        LinearScratchPool(
            base.tape.by_name("arith_scratch").start,
            base.tape.by_name("arith_scratch").length,
        ),
    )
    model = ModelOperations(builder, base.tape)
    probabilities = current_words(base, "probs")
    rng_state = list(range(layout.rng_state.start, layout.rng_state.end))
    bos = layout.tokenizer_config.start
    active = base.valid.start
    positions_remaining = base.remaining.start
    character = base.target.start
    anchor = builder.pointer

    _clear_region(builder, base.saved["k"])
    _clear_region(builder, base.saved["v"])
    _clear_region(builder, layout.sample_name)
    builder.set_byte(layout.sample_name_length.start, 0)
    operations.copy_byte(bos, base.token.start)
    builder.set_byte(base.position.start, 0)
    builder.set_byte(positions_remaining, BLOCK_SIZE)
    builder.set_byte(active, 1)
    builder.move_to(active)
    builder.emit("[")
    builder.clear_here()

    emit_wide_inference_position(builder, base)
    model.temperature_and_softmax27(
        region_words(base.logits),
        probabilities,
        base.softmax,
    )
    model.weighted_choice27(
        probabilities,
        rng_state,
        base.token.start,
        base.softmax,
    )
    with operations.scratch(2) as flags:
        is_bos, not_bos = flags
        operations.word_equal([base.token.start], [bos], is_bos)
        operations.is_zero(is_bos, not_bos)

        def append(program: BrainfuckBuilder) -> None:
            emit_token_id_to_character(
                program,
                operations,
                base.token.start,
                layout.tokenizer_seen,
                character,
            )
            _append_sample_character(
                program,
                operations,
                character,
                layout.sample_name_length.start,
                layout.sample_name,
            )
            program.move_to(base.position.start)
            program.emit("+")
            program.move_to(positions_remaining)
            program.emit("-")
            operations.nonzero(positions_remaining, active)
            program.move_to(not_bos)

        builder.if_nonzero_once(not_bos, append)
    builder.move_to(active)
    builder.emit("]")
    builder.move_to(anchor)
    _clear_region(builder, base.saved["k"])
    _clear_region(builder, base.saved["v"])
    if builder.pointer != anchor:
        raise AssertionError("one training sample changed its anchor")


def emit_training_samples(
    builder: BrainfuckBuilder,
    layout: FullTrainingLayout,
    count: int = SAMPLE_COUNT,
) -> None:
    """Generate and frame the canonical post-training sample sequence."""
    if count != SAMPLE_COUNT:
        raise ValueError("the canonical trainer emits exactly 20 samples")
    base = layout.update.backward.forward
    operations = BFOperations(
        builder,
        LinearScratchPool(
            base.tape.by_name("arith_scratch").start,
            base.tape.by_name("arith_scratch").length,
        ),
    )
    remaining = base.sequence_length.start
    run = base.invalid.start
    sample_index = list(
        range(layout.sample_index.start, layout.sample_index.end)
    )
    anchor = builder.pointer
    operations.set_word(sample_index, 1)
    builder.set_byte(remaining, count)
    builder.set_byte(run, 1)
    builder.move_to(run)
    builder.emit("[")
    builder.clear_here()
    emit_one_training_sample(builder, layout)
    emit_sample_record(
        builder,
        operations,
        sample_index,
        layout.sample_name_length.start,
        list(range(layout.sample_name.start, layout.sample_name.end)),
        base.output_byte.start,
        layout.sample_index_length.start,
        list(
            range(
                layout.sample_index_digits.start,
                layout.sample_index_digits.end,
            )
        ),
        list(range(layout.record_length.start, layout.record_length.end)),
    )
    operations.increment_word(sample_index)
    builder.move_to(remaining)
    builder.emit("-")
    operations.nonzero(remaining, run)
    builder.move_to(run)
    builder.emit("]")
    builder.move_to(anchor)
    if builder.pointer != anchor:
        raise AssertionError("training sample loop changed its anchor")
