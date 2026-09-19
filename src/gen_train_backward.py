#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate the Phase 2 whole-sequence Brainfuck backward gate."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from bfgen import BrainfuckBuilder
from bfops import Word
from gen_train_forward import (
    BLOCK_SIZE,
    FIELD_COUNTS,
    MLP_DIM,
    N_EMBD,
    RMS_LANES,
    VECTOR_LANES,
    VOCAB_SIZE,
    TrainingForwardLayout,
    current_words,
    emit_position_loop,
    emit_whole_sequence_forward,
    parameter_words,
    region_words,
    saved_words,
    training_forward_layout,
)
from layout import Region
from modelops import ModelOperations
from train_backward import FP_ONE, TrainingBackwardOperations
from train_forward import TrainingForwardOperations
from trainops import PARAMETER_COUNT, PARAMETER_TENSORS


@dataclass(frozen=True)
class TrainingBackwardLayout:
    """Forward storage plus persistent and current backward state."""

    forward: TrainingForwardLayout
    gradients: Region
    inverse_length: Region
    length_word: Region
    constant_one: Region
    one_hot: Region
    current: dict[str, Region]
    bwd_dq: Region
    bwd_dk: Region
    bwd_dv: Region
    bwd_d_res: Region
    attention_d_al: Region


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_backward_layout() -> TrainingBackwardLayout:
    forward = training_forward_layout()
    tape = forward.tape
    gradients = tape.allocate(
        "parameter_gradients",
        PARAMETER_COUNT * 8,
        f"{PARAMETER_COUNT} canonical wide-Q16.48 gradients",
        "backward and optimizer",
        alignment=8,
    )
    inverse_length = tape.allocate(
        "inverse_sequence_length", 8, "Q16.48", "backward step", alignment=8
    )
    length_word = tape.allocate(
        "sequence_length_word", 8, "Q16.48", "backward step", alignment=8
    )
    constant_one = tape.allocate(
        "backward_constant_one", 8, "Q16.48", "backward step", alignment=8
    )
    one_hot = tape.allocate(
        "loss_one_hot",
        VOCAB_SIZE * 8,
        f"{VOCAB_SIZE} Q16.48 words",
        "reverse position",
        alignment=8,
    )
    vector_counts = (
        ("dl", VOCAB_SIZE),
        ("dx", N_EMBD),
        ("d_h2", MLP_DIM),
        ("d_h1", MLP_DIM),
        ("d_xn_mlp", N_EMBD),
        ("d_x_mid", N_EMBD),
        ("d_ao", N_EMBD),
        ("d_xn", N_EMBD),
        ("d_x_in", N_EMBD),
        ("d_emb", N_EMBD),
        ("d_res", N_EMBD),
        ("current_dq", N_EMBD),
        ("current_dk", N_EMBD),
        ("current_dv", N_EMBD),
        ("vector_sum", N_EMBD),
    )
    current: dict[str, Region] = {}
    for name, count in vector_counts:
        current[name] = tape.allocate(
            f"backward_{name}",
            count * 8,
            f"{count} Q16.48 words",
            "backward position",
            alignment=8,
        )
    sequence_words = BLOCK_SIZE * N_EMBD
    bwd_dq = tape.allocate(
        "bwd_dq",
        sequence_words * 8,
        "8 x 32 Q16.48 words",
        "two-phase backward",
        alignment=8,
    )
    bwd_dk = tape.allocate(
        "bwd_dk",
        sequence_words * 8,
        "8 x 32 Q16.48 words",
        "two-phase backward",
        alignment=8,
    )
    bwd_dv = tape.allocate(
        "bwd_dv",
        sequence_words * 8,
        "8 x 32 Q16.48 words",
        "two-phase backward",
        alignment=8,
    )
    bwd_d_res = tape.allocate(
        "bwd_d_res",
        sequence_words * 8,
        "8 x 32 Q16.48 words",
        "two-phase backward",
        alignment=8,
    )
    dynamic_span = BLOCK_SIZE * forward.dynamic_attention.sequence_stride
    dynamic_span += forward.dynamic_attention.head_stride
    attention_d_al = tape.allocate(
        "attention_d_al_replicas",
        dynamic_span,
        "causal-source/head-element Q16.48 replicas",
        "attention backward",
        alignment=8,
    )
    tape.validate()
    return TrainingBackwardLayout(
        forward,
        gradients,
        inverse_length,
        length_word,
        constant_one,
        one_hot,
        current,
        bwd_dq,
        bwd_dk,
        bwd_dv,
        bwd_d_res,
        attention_d_al,
    )


def gradient_words(layout: TrainingBackwardLayout) -> dict[str, list[Word]]:
    all_words = region_words(layout.gradients)
    result: dict[str, list[Word]] = {}
    offset = 0
    for name, count in PARAMETER_TENSORS:
        result[name] = all_words[offset : offset + count]
        offset += count
    if offset != PARAMETER_COUNT:
        raise AssertionError("gradient tensor table differs")
    return result


def backward_words(layout: TrainingBackwardLayout, name: str) -> list[Word]:
    return region_words(layout.current[name])


def clear_words(builder: BrainfuckBuilder, values: Sequence[Word]) -> None:
    """Clear a word vector sequentially and restore the generation anchor."""
    anchor = builder.pointer
    for word in values:
        for cell in word:
            builder.move_to(cell)
            builder.clear_here()
    builder.move_to(anchor)


def emit_reverse_position_loop(
    builder: BrainfuckBuilder,
    layout: TrainingForwardLayout,
    operations: TrainingForwardOperations,
    body: Callable[[], None],
) -> None:
    """Run a pointer-balanced body for positions n-1 through zero."""
    anchor = builder.pointer
    operations.ops.copy_byte(layout.sequence_length.start, layout.position.start)
    operations.ops.copy_byte(layout.sequence_length.start, layout.remaining.start)
    builder.move_to(layout.remaining.start)
    builder.emit("[")
    builder.emit("-")
    builder.move_to(layout.position.start)
    builder.emit("-")
    body_entry = builder.pointer
    body()
    if builder.pointer != body_entry:
        raise AssertionError("reverse position body changed its anchor")
    builder.move_to(layout.remaining.start)
    builder.emit("]")
    builder.pointer = layout.remaining.start
    builder.move_to(anchor)


def emit_whole_sequence_backward(
    builder: BrainfuckBuilder,
    layout: TrainingBackwardLayout,
) -> None:
    """Execute the C oracle's reverse and forward backward phases exactly."""
    base = layout.forward
    training = TrainingForwardOperations(builder, base.tape)
    backward = TrainingBackwardOperations(builder, base.tape)
    model = ModelOperations(builder, base.tape)
    parameters = parameter_words(base)
    gradients = gradient_words(layout)
    token_cells = list(range(base.tokens.start, base.tokens.end))
    inverse_length = region_words(layout.inverse_length)[0]
    length_word = region_words(layout.length_word)[0]
    constant_one = region_words(layout.constant_one)[0]
    one_hot = region_words(layout.one_hot)
    bwd_dq = region_words(layout.bwd_dq)
    bwd_dk = region_words(layout.bwd_dk)
    bwd_dv = region_words(layout.bwd_dv)
    bwd_d_res = region_words(layout.bwd_d_res)

    def load(name: str) -> list[Word]:
        output = current_words(base, name)
        training.select_row(
            base.position.start,
            saved_words(base, name),
            BLOCK_SIZE,
            FIELD_COUNTS[name],
            output,
        )
        return output

    def load_backward(source: Sequence[Word], output_name: str) -> list[Word]:
        output = backward_words(layout, output_name)
        training.select_row(
            base.position.start,
            source,
            BLOCK_SIZE,
            N_EMBD,
            output,
        )
        return output

    backward.ops.set_word(constant_one, FP_ONE)
    backward.ops.clear_word(length_word)
    backward.ops.copy_byte(base.sequence_length.start, length_word[6])
    backward.ops.fp_div(constant_one, length_word, inverse_length)
    clear_words(builder, bwd_dk)
    clear_words(builder, bwd_dv)

    def reverse_position() -> None:
        training.select_byte(
            base.position.start,
            token_cells[1:],
            base.target.start,
        )
        probabilities = load("probs")
        clear_words(builder, one_hot)
        training.store_row(
            base.target.start,
            [constant_one],
            VOCAB_SIZE,
            one_hot,
        )
        dl = backward_words(layout, "dl")
        backward.probability_loss_gradient(
            probabilities,
            one_hot,
            inverse_length,
            dl,
            base.softmax,
        )

        x_out = load("x_out")
        dx = backward_words(layout, "dx")
        clear_words(builder, dx)
        backward.wide_linear_backward_input(
            parameters["lm_head"],
            dl,
            VOCAB_SIZE,
            N_EMBD,
            dx,
            base.wide32,
        )
        backward.wide_linear_backward_weights(
            x_out,
            dl,
            VOCAB_SIZE,
            N_EMBD,
            gradients["lm_head"],
            base.wide32,
        )

        d_h2 = backward_words(layout, "d_h2")
        clear_words(builder, d_h2)
        backward.wide_linear_backward_input(
            parameters["layers.0.mlp_fc2"],
            dx,
            N_EMBD,
            MLP_DIM,
            d_h2,
            base.wide128,
        )
        mlp_post = load("mlp_post")
        backward.wide_linear_backward_weights(
            mlp_post,
            dx,
            N_EMBD,
            MLP_DIM,
            gradients["layers.0.mlp_fc2"],
            base.wide128,
        )

        mlp_pre = load("mlp_pre")
        d_h1 = backward_words(layout, "d_h1")
        backward.relu_backward(
            mlp_pre,
            d_h2,
            d_h1,
            base.relu_controls,
            base.relu_lanes,
            MLP_DIM * 8 + 8,
            VECTOR_LANES,
        )
        d_xn_mlp = backward_words(layout, "d_xn_mlp")
        clear_words(builder, d_xn_mlp)
        backward.wide_linear_backward_input(
            parameters["layers.0.mlp_fc1"],
            d_h1,
            MLP_DIM,
            N_EMBD,
            d_xn_mlp,
            base.wide32,
        )
        xn_mlp = load("xn_mlp")
        backward.wide_linear_backward_weights(
            xn_mlp,
            d_h1,
            MLP_DIM,
            N_EMBD,
            gradients["layers.0.mlp_fc1"],
            base.wide32,
        )

        x_mid = load("x_mid")
        rms_mlp = load("rms_mlp")[0]
        rms_ms_mlp = load("rms_ms_mlp")[0]
        d_x_mid = backward_words(layout, "d_x_mid")
        clear_words(builder, d_x_mid)
        backward.rmsnorm_backward(
            x_mid,
            rms_mlp,
            rms_ms_mlp,
            d_xn_mlp,
            d_x_mid,
            base.rms_controls,
            base.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )
        vector_sum = backward_words(layout, "vector_sum")
        model.vector_add32(
            dx,
            d_x_mid,
            vector_sum,
            base.rms_controls,
            base.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )
        model.copy_words(vector_sum, dx)

        d_ao = backward_words(layout, "d_ao")
        clear_words(builder, d_ao)
        backward.wide_linear_backward_input(
            parameters["layers.0.attn_wo"],
            dx,
            N_EMBD,
            N_EMBD,
            d_ao,
            base.wide32,
        )
        attn_out = load("attn_out")
        backward.wide_linear_backward_weights(
            attn_out,
            dx,
            N_EMBD,
            N_EMBD,
            gradients["layers.0.attn_wo"],
            base.wide32,
        )

        query = load("q")
        attention_weights = load("attn_w")
        current_dq = backward_words(layout, "current_dq")
        backward.attention_backward(
            base.position.start,
            d_ao,
            query,
            saved_words(base, "k"),
            saved_words(base, "v"),
            attention_weights,
            current_dq,
            bwd_dk,
            bwd_dv,
            base.dynamic_attention,
            layout.attention_d_al,
        )
        training.store_row(
            base.position.start,
            current_dq,
            BLOCK_SIZE,
            bwd_dq,
        )
        training.store_row(
            base.position.start,
            dx,
            BLOCK_SIZE,
            bwd_d_res,
        )

    emit_reverse_position_loop(builder, base, training, reverse_position)

    def forward_position() -> None:
        current_dq = load_backward(bwd_dq, "current_dq")
        current_dk = load_backward(bwd_dk, "current_dk")
        current_dv = load_backward(bwd_dv, "current_dv")
        d_xn = backward_words(layout, "d_xn")
        clear_words(builder, d_xn)
        xn_attn = load("xn_attn")
        for tensor_name, output_gradient in (
            ("layers.0.attn_wq", current_dq),
            ("layers.0.attn_wk", current_dk),
            ("layers.0.attn_wv", current_dv),
        ):
            backward.wide_linear_backward_input(
                parameters[tensor_name],
                output_gradient,
                N_EMBD,
                N_EMBD,
                d_xn,
                base.wide32,
            )
            backward.wide_linear_backward_weights(
                xn_attn,
                output_gradient,
                N_EMBD,
                N_EMBD,
                gradients[tensor_name],
                base.wide32,
            )

        x_in = load("x_in")
        rms_attn = load("rms_attn")[0]
        rms_ms_attn = load("rms_ms_attn")[0]
        d_x_in = backward_words(layout, "d_x_in")
        clear_words(builder, d_x_in)
        backward.rmsnorm_backward(
            x_in,
            rms_attn,
            rms_ms_attn,
            d_xn,
            d_x_in,
            base.rms_controls,
            base.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )
        d_res = load_backward(bwd_d_res, "d_res")
        vector_sum = backward_words(layout, "vector_sum")
        model.vector_add32(
            d_x_in,
            d_res,
            vector_sum,
            base.rms_controls,
            base.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )
        model.copy_words(vector_sum, d_x_in)

        emb = load("emb")
        rms_init = load("rms_init")[0]
        rms_ms_init = load("rms_ms_init")[0]
        d_emb = backward_words(layout, "d_emb")
        clear_words(builder, d_emb)
        backward.rmsnorm_backward(
            emb,
            rms_init,
            rms_ms_init,
            d_x_in,
            d_emb,
            base.rms_controls,
            base.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )

        training.select_byte(
            base.position.start,
            token_cells[:BLOCK_SIZE],
            base.token.start,
        )
        selected_row = region_words(base.token_embedding)
        accumulated_row = region_words(base.position_embedding)
        training.select_row(
            base.token.start,
            gradients["wte"],
            VOCAB_SIZE,
            N_EMBD,
            selected_row,
        )
        model.vector_add32(
            selected_row,
            d_emb,
            accumulated_row,
            base.rms_controls,
            base.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )
        training.store_row(
            base.token.start,
            accumulated_row,
            VOCAB_SIZE,
            gradients["wte"],
        )
        training.select_row(
            base.position.start,
            gradients["wpe"],
            BLOCK_SIZE,
            N_EMBD,
            selected_row,
        )
        model.vector_add32(
            selected_row,
            d_emb,
            accumulated_row,
            base.rms_controls,
            base.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )
        training.store_row(
            base.position.start,
            accumulated_row,
            BLOCK_SIZE,
            gradients["wpe"],
        )

    emit_position_loop(builder, base, training, forward_position)


def generate(
    output: Path,
    map_path: Path | None,
    expected_positions: int = 7,
) -> tuple[int, str]:
    if not 1 <= expected_positions <= BLOCK_SIZE:
        raise ValueError("expected backward positions must be in 1..8")
    layout = training_backward_layout()
    base = layout.forward
    builder = BrainfuckBuilder(direct_output=output)
    try:
        for region in (base.parameters, base.sequence_length, base.tokens):
            for cell in range(region.start, region.end):
                builder.move_to(cell)
                builder.emit(",")
        operations = TrainingForwardOperations(builder, base.tape)
        operations.ops.byte_equal_constant(
            base.sequence_length.start,
            expected_positions,
            base.valid.start,
        )
        operations.ops.is_zero(base.valid.start, base.invalid.start)

        def emit_valid(program: BrainfuckBuilder) -> None:
            emit_whole_sequence_forward(program, base)
            emit_whole_sequence_backward(program, layout)
            program.print_constant(b"BFBW", base.output_byte.start)
            for region in (base.loss, layout.gradients):
                for cell in range(region.start, region.end):
                    program.move_to(cell)
                    program.emit(".")
            program.move_to(base.valid.start)

        builder.if_nonzero_once(base.valid.start, emit_valid)

        def emit_invalid(program: BrainfuckBuilder) -> None:
            program.print_constant(b"BACKWARD_ERROR\n", base.output_byte.start)

        builder.if_nonzero_once(base.invalid.start, emit_invalid)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(
            layout.forward.tape.render_map(
                "Phase 2 whole-sequence backward tape map"
            ),
            encoding="utf-8",
        )
    return output.stat().st_size, sha256(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map", type=Path)
    parser.add_argument("--positions", type=int, default=7)
    arguments = parser.parse_args()
    size, digest = generate(
        arguments.output,
        arguments.map,
        arguments.positions,
    )
    print(f"generated={arguments.output} bytes={size}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
