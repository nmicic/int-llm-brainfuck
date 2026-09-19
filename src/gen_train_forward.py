#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate the Phase 2 whole-sequence Brainfuck forward/loss gate."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from bfgen import BrainfuckBuilder
from bfops import BFOperations, LinearScratchPool, Word
from layout import Region, TapeAllocator
from modelops import (
    DynamicAttentionWorkspace,
    ModelOperations,
    SamplingWorkspace,
)
from train_forward import TrainingForwardOperations, WideMatrixWorkspace
from trainops import PARAMETER_COUNT, PARAMETER_TENSORS


BLOCK_SIZE = 8
N_EMBD = 32
N_HEAD = 4
MLP_DIM = 128
VOCAB_SIZE = 27
MATRIX_LANES = 160
RMS_LANES = 192
DYNAMIC_ATTENTION_LANES = 512
VECTOR_LANES = 64
SOFTMAX_LANES = 384

FORWARD_FIELDS = (
    ("emb", N_EMBD),
    ("rms_init", 1),
    ("rms_ms_init", 1),
    ("x_in", N_EMBD),
    ("rms_attn", 1),
    ("rms_ms_attn", 1),
    ("xn_attn", N_EMBD),
    ("q", N_EMBD),
    ("k", N_EMBD),
    ("v", N_EMBD),
    ("attn_w", N_HEAD * BLOCK_SIZE),
    ("attn_out", N_EMBD),
    ("x_mid", N_EMBD),
    ("rms_mlp", 1),
    ("rms_ms_mlp", 1),
    ("xn_mlp", N_EMBD),
    ("mlp_pre", MLP_DIM),
    ("mlp_post", MLP_DIM),
    ("x_out", N_EMBD),
    ("probs", VOCAB_SIZE),
)
FIELD_COUNTS = dict(FORWARD_FIELDS)


@dataclass(frozen=True)
class TrainingForwardLayout:
    tape: TapeAllocator
    output_byte: Region
    valid: Region
    invalid: Region
    sequence_length: Region
    position: Region
    remaining: Region
    token: Region
    target: Region
    tokens: Region
    parameters: Region
    token_embedding: Region
    position_embedding: Region
    linear_output32: Region
    logits: Region
    total_loss: Region
    loss: Region
    current: dict[str, Region]
    saved: dict[str, Region]
    rms_controls: Region
    rms_lanes: Region
    wide32: WideMatrixWorkspace
    wide128: WideMatrixWorkspace
    dynamic_attention: DynamicAttentionWorkspace
    relu_controls: Region
    relu_lanes: Region
    softmax: SamplingWorkspace


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def allocate_wide_workspace(
    tape: TapeAllocator,
    name: str,
    nin: int,
    max_nout: int,
) -> WideMatrixWorkspace:
    row_stride = 8 * nin
    lane_length = row_stride + 8
    control_length = row_stride * max_nout + 1
    outer = tape.allocate(
        f"{name}_outer_controls",
        control_length,
        "traveling row markers",
        "wide linear layers",
        alignment=8,
    )
    inner = tape.allocate(
        f"{name}_inner_controls",
        control_length,
        "traveling column markers",
        "wide linear layers",
        alignment=8,
    )
    scratch = tape.allocate(
        f"{name}_sliding_scratch",
        MATRIX_LANES * lane_length + row_stride * (max_nout + 1),
        f"{MATRIX_LANES} overlapping traveling byte lanes",
        "wide linear layers",
        alignment=8,
    )
    outputs = tape.allocate(
        f"{name}_row_outputs",
        row_stride * max_nout + 8,
        "eight result bytes per row-stride record",
        "wide linear layers",
        alignment=8,
    )
    return WideMatrixWorkspace(
        outer,
        inner,
        scratch,
        outputs,
        nin,
        max_nout,
        MATRIX_LANES,
    )


def training_forward_layout() -> TrainingForwardLayout:
    tape = TapeAllocator()
    output_byte = tape.allocate("output_byte", 1, "byte", "diagnostic output")
    valid = tape.allocate("forward_valid", 1, "boolean", "diagnostic gate")
    invalid = tape.allocate("forward_invalid", 1, "boolean", "diagnostic gate")
    sequence_length = tape.allocate(
        "sequence_length", 1, "u8", "whole-sequence forward"
    )
    position = tape.allocate("position", 1, "u8", "forward loops")
    remaining = tape.allocate("positions_remaining", 1, "u8", "forward loops")
    token = tape.allocate("current_token", 1, "u8", "forward position")
    target = tape.allocate("current_target", 1, "u8", "loss position")
    tokens = tape.allocate(
        "tokens", BLOCK_SIZE + 1, "nine u8 token ids", "training step"
    )
    tape.align(8)
    parameters = tape.allocate(
        "parameters",
        PARAMETER_COUNT * 8,
        f"{PARAMETER_COUNT} canonical wide-Q16.48 parameters",
        "entire training",
        alignment=8,
    )
    token_embedding = tape.allocate(
        "current_token_embedding", N_EMBD * 8, "32 Q16.48", "forward position"
    )
    position_embedding = tape.allocate(
        "current_position_embedding",
        N_EMBD * 8,
        "32 Q16.48",
        "forward position",
    )
    linear_output32 = tape.allocate(
        "current_linear_output32", N_EMBD * 8, "32 Q16.48", "forward position"
    )
    logits = tape.allocate(
        "current_logits", VOCAB_SIZE * 8, "27 Q16.48", "loss position"
    )
    total_loss = tape.allocate(
        "total_loss", 8, "Q16.48", "whole-sequence forward"
    )
    loss = tape.allocate("average_loss", 8, "Q16.48", "training step")

    current: dict[str, Region] = {}
    saved: dict[str, Region] = {}
    for name, count in FORWARD_FIELDS:
        current[name] = tape.allocate(
            f"current_{name}",
            count * 8,
            f"{count} Q16.48 words",
            "forward position",
            alignment=8,
        )
    for name, count in FORWARD_FIELDS:
        saved[name] = tape.allocate(
            f"fwd_{name}",
            BLOCK_SIZE * count * 8,
            f"8 x {count} Q16.48 words",
            "forward and backward step",
            alignment=8,
        )

    tape.allocate(
        "row_copy_controls",
        MLP_DIM * 8 + 1,
        "sequential byte-copy markers",
        "runtime row loads and stores",
    )
    tape.allocate(
        "row_copy_temporary",
        MLP_DIM * 8 + 1,
        "parallel byte-copy temporary lane",
        "runtime row loads and stores",
    )
    tape.allocate(
        "arith_scratch",
        4_096,
        "typed byte scratch",
        "primitive calls",
        alignment=8,
    )
    rms_lane_length = N_EMBD * 8 + 8
    rms_controls = tape.allocate(
        "rms_controls",
        rms_lane_length,
        "traveling markers at stride eight",
        "RMSNorm",
        alignment=8,
    )
    rms_lanes = tape.allocate(
        "rms_lanes",
        RMS_LANES * rms_lane_length,
        f"{RMS_LANES} byte lanes",
        "RMSNorm and vector add",
        alignment=8,
    )
    wide32 = allocate_wide_workspace(tape, "wide_matrix32", 32, 128)
    wide128 = allocate_wide_workspace(tape, "wide_matrix128", 128, 32)

    dynamic_span = BLOCK_SIZE * 256 + 64
    dynamic_head_controls = tape.allocate(
        "dynamic_attention_head_controls",
        N_HEAD * 64 + 1,
        "traveling head markers",
        "causal attention",
        alignment=8,
    )
    dynamic_sequence_controls = tape.allocate(
        "dynamic_attention_sequence_controls",
        dynamic_span,
        "traveling sequence markers",
        "causal attention",
        alignment=8,
    )
    dynamic_inner_controls = tape.allocate(
        "dynamic_attention_inner_controls",
        dynamic_span,
        "traveling head-element markers",
        "causal attention",
        alignment=8,
    )
    dynamic_active_flags = tape.allocate(
        "dynamic_attention_active_flags",
        dynamic_span,
        "runtime causal-source flags",
        "causal attention",
        alignment=8,
    )
    dynamic_q_replica = tape.allocate(
        "dynamic_attention_q_replica",
        dynamic_span + 256,
        "Q replicated by causal source",
        "causal attention",
        alignment=8,
    )
    dynamic_scores = tape.allocate(
        "dynamic_attention_scores",
        dynamic_span,
        "Q16.48 score records",
        "causal attention",
        alignment=8,
    )
    dynamic_weights = tape.allocate(
        "dynamic_attention_weights",
        dynamic_span,
        "Q16.48 normalized weight records",
        "causal attention",
        alignment=8,
    )
    dynamic_scratch = tape.allocate(
        "dynamic_attention_scratch",
        DYNAMIC_ATTENTION_LANES * 264 + dynamic_span + 256,
        f"{DYNAMIC_ATTENTION_LANES} overlapping byte lanes",
        "causal attention",
        alignment=8,
    )
    dynamic_attention = DynamicAttentionWorkspace(
        dynamic_head_controls,
        dynamic_sequence_controls,
        dynamic_inner_controls,
        dynamic_active_flags,
        dynamic_q_replica,
        dynamic_scores,
        dynamic_weights,
        dynamic_scratch,
        DYNAMIC_ATTENTION_LANES,
    )

    relu_lane_length = MLP_DIM * 8 + 8
    relu_controls = tape.allocate(
        "relu_controls",
        relu_lane_length,
        "traveling markers at stride eight",
        "MLP ReLU",
        alignment=8,
    )
    relu_lanes = tape.allocate(
        "relu_lanes",
        VECTOR_LANES * relu_lane_length,
        f"{VECTOR_LANES} byte lanes",
        "MLP ReLU",
        alignment=8,
    )
    softmax_lane_length = VOCAB_SIZE * 8 + 8
    softmax_controls = tape.allocate(
        "softmax_controls",
        softmax_lane_length,
        "traveling markers at stride eight",
        "training softmax",
        alignment=8,
    )
    softmax_lanes = tape.allocate(
        "softmax_lanes",
        SOFTMAX_LANES * softmax_lane_length,
        f"{SOFTMAX_LANES} byte lanes",
        "training softmax",
        alignment=8,
    )
    softmax = SamplingWorkspace(
        softmax_controls,
        softmax_lanes,
        SOFTMAX_LANES,
        softmax_lane_length,
    )
    tape.validate()
    return TrainingForwardLayout(
        tape,
        output_byte,
        valid,
        invalid,
        sequence_length,
        position,
        remaining,
        token,
        target,
        tokens,
        parameters,
        token_embedding,
        position_embedding,
        linear_output32,
        logits,
        total_loss,
        loss,
        current,
        saved,
        rms_controls,
        rms_lanes,
        wide32,
        wide128,
        dynamic_attention,
        relu_controls,
        relu_lanes,
        softmax,
    )


def region_words(region: Region) -> list[list[int]]:
    if region.length % 8:
        raise ValueError(f"{region.name} is not a word-aligned region")
    return [
        list(range(region.start + offset, region.start + offset + 8))
        for offset in range(0, region.length, 8)
    ]


def parameter_words(layout: TrainingForwardLayout) -> dict[str, list[Word]]:
    all_words = region_words(layout.parameters)
    result: dict[str, list[Word]] = {}
    offset = 0
    for name, count in PARAMETER_TENSORS:
        result[name] = all_words[offset : offset + count]
        offset += count
    if offset != PARAMETER_COUNT:
        raise AssertionError("parameter tensor table differs")
    return result


def current_words(layout: TrainingForwardLayout, name: str) -> list[Word]:
    return region_words(layout.current[name])


def saved_words(layout: TrainingForwardLayout, name: str) -> list[Word]:
    return region_words(layout.saved[name])


def emit_position_loop(
    builder: BrainfuckBuilder,
    layout: TrainingForwardLayout,
    operations: TrainingForwardOperations,
    body: Callable[[], None],
) -> None:
    """Run a pointer-balanced body for positions zero through n-1."""
    anchor = builder.pointer
    builder.set_byte(layout.position.start, 0)
    operations.ops.copy_byte(
        layout.sequence_length.start,
        layout.remaining.start,
    )
    builder.move_to(layout.remaining.start)
    builder.emit("[")
    builder.emit("-")
    body_entry = builder.pointer
    body()
    if builder.pointer != body_entry:
        raise AssertionError("forward position body changed its anchor")
    builder.move_to(layout.position.start)
    builder.emit("+")
    builder.move_to(layout.remaining.start)
    builder.emit("]")
    builder.pointer = layout.remaining.start
    builder.move_to(anchor)


def emit_whole_sequence_forward(
    builder: BrainfuckBuilder,
    layout: TrainingForwardLayout,
) -> None:
    """Execute the C oracle's six forward loop groups in source order."""
    training = TrainingForwardOperations(builder, layout.tape)
    model = ModelOperations(builder, layout.tape)
    parameters = parameter_words(layout)
    token_cells = list(range(layout.tokens.start, layout.tokens.end))
    token_embedding = region_words(layout.token_embedding)
    position_embedding = region_words(layout.position_embedding)
    linear_output32 = region_words(layout.linear_output32)
    logits = region_words(layout.logits)
    total_loss = region_words(layout.total_loss)[0]
    loss = region_words(layout.loss)[0]

    def load(name: str) -> list[Word]:
        output = current_words(layout, name)
        training.select_row(
            layout.position.start,
            saved_words(layout, name),
            BLOCK_SIZE,
            FIELD_COUNTS[name],
            output,
        )
        return output

    def store(name: str) -> None:
        training.store_row(
            layout.position.start,
            current_words(layout, name),
            BLOCK_SIZE,
            saved_words(layout, name),
        )

    def embeddings_and_initial_norm() -> None:
        training.select_byte(
            layout.position.start,
            token_cells[:BLOCK_SIZE],
            layout.token.start,
        )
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
        emb = current_words(layout, "emb")
        x_in = current_words(layout, "x_in")
        model.vector_add32(
            token_embedding,
            position_embedding,
            emb,
            layout.rms_controls,
            layout.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )
        model.rmsnorm(
            emb,
            x_in,
            layout.rms_controls,
            layout.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
            scale_output=current_words(layout, "rms_init")[0],
            mean_epsilon_output=current_words(layout, "rms_ms_init")[0],
        )
        for name in ("emb", "rms_init", "rms_ms_init", "x_in"):
            store(name)

    emit_position_loop(builder, layout, training, embeddings_and_initial_norm)

    def attention_norm_and_qkv() -> None:
        x_in = load("x_in")
        xn_attn = current_words(layout, "xn_attn")
        model.rmsnorm(
            x_in,
            xn_attn,
            layout.rms_controls,
            layout.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
            scale_output=current_words(layout, "rms_attn")[0],
            mean_epsilon_output=current_words(layout, "rms_ms_attn")[0],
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
        for name in (
            "rms_attn",
            "rms_ms_attn",
            "xn_attn",
            "q",
            "k",
            "v",
        ):
            store(name)

    emit_position_loop(builder, layout, training, attention_norm_and_qkv)

    def causal_attention() -> None:
        q = load("q")
        attention_output = current_words(layout, "attn_out")
        model.attention_dynamic(
            layout.position.start,
            q,
            saved_words(layout, "k"),
            saved_words(layout, "v"),
            attention_output,
            layout.dynamic_attention,
        )
        current_weights = current_words(layout, "attn_w")
        for head in range(N_HEAD):
            for source in range(BLOCK_SIZE):
                workspace_start = (
                    layout.dynamic_attention.weights.start
                    + head * layout.dynamic_attention.head_stride
                    + source * layout.dynamic_attention.sequence_stride
                )
                model.ops.copy_word(
                    list(range(workspace_start, workspace_start + 8)),
                    current_weights[head * BLOCK_SIZE + source],
                )
        store("attn_w")
        store("attn_out")

    emit_position_loop(builder, layout, training, causal_attention)

    def attention_projection_and_residual() -> None:
        attention_output = load("attn_out")
        x_in = load("x_in")
        training.wide_linear(
            attention_output,
            parameters["layers.0.attn_wo"],
            N_EMBD,
            N_EMBD,
            linear_output32,
            layout.wide32,
        )
        model.vector_add32(
            linear_output32,
            x_in,
            current_words(layout, "x_mid"),
            layout.rms_controls,
            layout.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )
        store("x_mid")

    emit_position_loop(
        builder,
        layout,
        training,
        attention_projection_and_residual,
    )

    def mlp() -> None:
        x_mid = load("x_mid")
        xn_mlp = current_words(layout, "xn_mlp")
        model.rmsnorm(
            x_mid,
            xn_mlp,
            layout.rms_controls,
            layout.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
            scale_output=current_words(layout, "rms_mlp")[0],
            mean_epsilon_output=current_words(layout, "rms_ms_mlp")[0],
        )
        mlp_pre = current_words(layout, "mlp_pre")
        mlp_post = current_words(layout, "mlp_post")
        training.wide_linear(
            xn_mlp,
            parameters["layers.0.mlp_fc1"],
            MLP_DIM,
            N_EMBD,
            mlp_pre,
            layout.wide32,
        )
        model.copy_words(mlp_pre, mlp_post)
        model.relu_in_place(
            mlp_post,
            layout.relu_controls,
            layout.relu_lanes,
            MLP_DIM * 8 + 8,
            VECTOR_LANES,
        )
        training.wide_linear(
            mlp_post,
            parameters["layers.0.mlp_fc2"],
            N_EMBD,
            MLP_DIM,
            linear_output32,
            layout.wide128,
        )
        model.vector_add32(
            linear_output32,
            x_mid,
            current_words(layout, "x_out"),
            layout.rms_controls,
            layout.rms_lanes,
            N_EMBD * 8 + 8,
            RMS_LANES,
        )
        for name in (
            "rms_mlp",
            "rms_ms_mlp",
            "xn_mlp",
            "mlp_pre",
            "mlp_post",
            "x_out",
        ):
            store(name)

    emit_position_loop(builder, layout, training, mlp)

    training.ops.clear_word(total_loss)

    def lm_head_softmax_and_loss() -> None:
        x_out = load("x_out")
        training.select_byte(
            layout.position.start,
            token_cells[1:],
            layout.target.start,
        )
        training.wide_linear(
            x_out,
            parameters["lm_head"],
            VOCAB_SIZE,
            N_EMBD,
            logits,
            layout.wide32,
        )
        training.softmax(
            logits,
            current_words(layout, "probs"),
            layout.softmax,
        )
        store("probs")
        training.accumulate_cross_entropy(
            current_words(layout, "probs"),
            layout.target.start,
            total_loss,
        )

    emit_position_loop(builder, layout, training, lm_head_softmax_and_loss)
    training.average_loss(
        total_loss,
        layout.sequence_length.start,
        loss,
    )


def generate(
    output: Path,
    map_path: Path | None,
    expected_positions: int = 7,
) -> tuple[int, str]:
    if not 1 <= expected_positions <= BLOCK_SIZE:
        raise ValueError("expected forward positions must be in 1..8")
    layout = training_forward_layout()
    builder = BrainfuckBuilder(streaming=True)
    try:
        for region in (layout.parameters, layout.sequence_length, layout.tokens):
            for cell in range(region.start, region.end):
                builder.move_to(cell)
                builder.emit(",")
        operations = TrainingForwardOperations(builder, layout.tape)
        operations.ops.byte_equal_constant(
            layout.sequence_length.start,
            expected_positions,
            layout.valid.start,
        )
        operations.ops.is_zero(layout.valid.start, layout.invalid.start)

        def emit_valid(program: BrainfuckBuilder) -> None:
            emit_whole_sequence_forward(program, layout)
            program.print_constant(b"BFFW", layout.output_byte.start)
            program.move_to(layout.sequence_length.start)
            program.emit(".")
            for cell in range(layout.loss.start, layout.loss.end):
                program.move_to(cell)
                program.emit(".")
            program.move_to(layout.valid.start)

        builder.if_nonzero_once(layout.valid.start, emit_valid)

        def emit_invalid(program: BrainfuckBuilder) -> None:
            program.print_constant(b"FORWARD_ERROR\n", layout.output_byte.start)

        builder.if_nonzero_once(layout.invalid.start, emit_invalid)
        builder.write(output)
    finally:
        builder.close()
    if map_path is not None:
        map_path.write_text(
            layout.tape.render_map("Phase 2 whole-sequence forward tape map"),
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
