#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Phase 1 deterministic architecture emitter (staged diagnostic modes)."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from bfgen import BrainfuckBuilder
from bfops import BFOperations, StridedScratchPool
from layout import MODEL_BYTES, phase1_layout
from modelops import (
    AttentionWorkspace,
    DynamicAttentionWorkspace,
    MatrixWorkspace,
    ModelOperations,
    SamplingWorkspace,
)


ROOT = Path(__file__).resolve().parents[1]
CANONICAL_MODEL = ROOT / "model/uniform-f12.mgwi"
CANONICAL_SHA256 = "6f2e5e2e97840e65a4c9edc0a70f48cede5e02f15bd2a0dbe8285b5d9bf81e51"
INDEX_END = 1_184
LOCAL_ERROR_CELL = 1_184
WEIGHT_ELEMENTS = 14_272
DECODE_LANES = 64
GENERATION_BLOCK_SIZE = 8
MAX_SAMPLE_COUNT = 20
if MAX_SAMPLE_COUNT * GENERATION_BLOCK_SIZE >= 256:
    raise AssertionError("the one-byte inference step counter would overflow")
TENSOR_BOUNDARIES = (
    (0, 864, 1_184),
    (1, 256, 2_912),
    (2, 864, 3_424),
    (3, 1_024, 5_152),
    (4, 1_024, 7_200),
    (5, 1_024, 9_248),
    (6, 1_024, 11_296),
    (7, 4_096, 13_344),
    (8, 4_096, 21_536),
    (9, 26, 29_728),
    (10, 1, 29_936),
)
TRACE_STAGES = {
    "x0pre": 1,
    "x0": 2,
    "xn": 3,
    "qkv": 4,
    "attention": 5,
    "ao": 6,
    "xmid": 7,
    "xnm": 8,
    "h1pre": 9,
    "h1relu": 10,
    "xout": 11,
    "logits": 12,
    "aodynamic": 13,
    "sample0": 14,
    "name0": 15,
    "boundary0": 19,
}


def checked_model_prefix(path: Path) -> bytes:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) != MODEL_BYTES or digest != CANONICAL_SHA256:
        raise ValueError(
            f"canonical MGWI pin mismatch: bytes={len(raw)} sha256={digest}"
        )
    return raw[:INDEX_END]


def emit_exact_load(builder: BrainfuckBuilder) -> None:
    builder.move_to(0)
    for offset in range(MODEL_BYTES):
        builder.emit(",")
        if offset + 1 != MODEL_BYTES:
            builder.emit(">")
            builder.pointer += 1
    if builder.pointer != MODEL_BYTES - 1:
        raise AssertionError("MGWI loader pointer drift")


def emit_validated(
    builder: BrainfuckBuilder,
    tape,
    prefix: bytes,
    accept,
) -> None:
    error = tape.by_name("model_error").start
    valid = tape.by_name("valid_path").start
    output = tape.by_name("output_byte").start
    saved = tape.by_name("borrowed_payload_save").start

    emit_exact_load(builder)

    # Cell 1184 is the first payload byte.  Borrow it as a nearby validation
    # accumulator, preserving and restoring its runtime value.  No model
    # payload byte is embedded by the generator.
    builder.move_byte(LOCAL_ERROR_CELL, saved)
    builder.set_byte(error, 0)
    builder.set_byte(valid, 1)
    builder.move_to(0)
    for address, expected in enumerate(prefix):
        builder.compare_known_byte(address, expected, LOCAL_ERROR_CELL)

    # Move the validation result to work tape, then restore the borrowed raw
    # payload byte before either control path runs.
    builder.move_byte(LOCAL_ERROR_CELL, error)
    builder.move_byte(saved, LOCAL_ERROR_CELL)

    def reject(program: BrainfuckBuilder) -> None:
        program.set_byte(valid, 0)
        program.print_constant(b"MODEL_ERROR\n", output)

    builder.if_nonzero_once(error, reject)

    builder.if_nonzero_once(valid, accept)


def generate_validation(model_path: Path) -> tuple[bytes, str]:
    prefix = checked_model_prefix(model_path)
    tape = phase1_layout()
    output = tape.by_name("output_byte").start
    builder = BrainfuckBuilder()

    def accept(program: BrainfuckBuilder) -> None:
        program.print_constant(b"MODEL_OK\n", output)

    emit_validated(builder, tape, prefix, accept)
    return builder.render(), tape.render_map()


def boundary_header() -> bytes:
    result = bytearray(b"BFD1")
    for tensor, elements, payload in TENSOR_BOUNDARIES:
        result.append(tensor)
        result.extend(elements.to_bytes(4, "little"))
        result.extend(payload.to_bytes(4, "little"))
    return bytes(result)


def generate_decode(model_path: Path) -> tuple[bytes, str]:
    prefix = checked_model_prefix(model_path)
    tape = phase1_layout()
    tape.align(8)
    lane_length = 2 * WEIGHT_ELEMENTS + 2
    controls = tape.allocate(
        "decode_controls",
        lane_length,
        "traveling-loop marker every two cells",
        "model decode diagnostic",
        alignment=2,
    )
    decode_scratch = tape.allocate(
        "decode_scratch_lanes",
        DECODE_LANES * lane_length,
        f"{DECODE_LANES} parallel byte lanes",
        "model decode diagnostic",
        alignment=2,
    )
    output_cell = tape.by_name("output_byte").start
    builder = BrainfuckBuilder()

    def accept(program: BrainfuckBuilder) -> None:
        anchor = program.pointer
        program.print_constant(boundary_header(), output_cell)

        # Permanent marker cells let the lexical BF loop migrate through all
        # packed int16 values while every parallel scratch address advances by
        # the same two-cell stride.
        program.move_to(controls.start)
        for _ in range(WEIGHT_ELEMENTS):
            program.emit("+>>")
            program.pointer += 2
        sentinel = controls.start + 2 * WEIGHT_ELEMENTS
        if program.pointer != sentinel:
            raise AssertionError("decode marker initialization drift")
        program.move_to(controls.start)
        program.emit("[")

        pool = StridedScratchPool(
            decode_scratch.start, lane_length, DECODE_LANES
        )
        persistent = pool.allocate(13)
        (
            zero,
            low_work,
            low_quotient,
            low_remainder,
            high_work,
            high_quotient,
            high_remainder,
            byte4,
            byte5,
            byte6,
            byte7,
            sign,
            active,
        ) = persistent
        ops = BFOperations(program, pool)
        q_low = 1_184
        q_high = 1_185
        ops.set_byte(zero, 0)
        for _ in range(4):
            program.move_to(zero)
            program.emit(".")
        program.move_to(controls.start)
        ops.copy_byte(q_low, low_work)
        ops.copy_byte(q_high, high_work)
        ops.copy_byte(low_work, byte4)
        for _ in range(4):
            ops.shift_left_one([byte4], [byte4])
            ops.half_byte(low_work, low_quotient, low_remainder)
            program.move_byte(low_quotient, low_work)
        ops.copy_byte(high_work, byte5)
        for _ in range(4):
            ops.shift_left_one([byte5], [byte5])
            ops.half_byte(high_work, high_quotient, high_remainder)
            program.move_byte(high_quotient, high_work)
        ops.word_add([low_work], [byte5], [byte5])
        ops.copy_byte(high_work, byte6)
        ops.sign_bit([q_high], sign)
        ops.set_byte(byte7, 0)
        ops.nonzero(sign, active)

        def extend_negative(inner: BrainfuckBuilder) -> None:
            inner.move_to(byte6)
            inner.emit("+" * 240)
            inner.move_to(byte7)
            inner.emit("-" )
            inner.move_to(active)

        program.if_nonzero_once(active, extend_negative)
        for cell in (byte4, byte5, byte6, byte7):
            program.move_to(cell)
            program.emit(".")
        program.move_to(controls.start + 2)
        program.emit("]")
        # The source body is emitted once, but the runtime exits on the
        # sentinel after WEIGHT_ELEMENTS migrations.
        program.pointer = sentinel

        for index in range(26):
            program.move_to(29_728 + index * 8)
            program.emit(".")
        for index in range(8):
            program.move_to(29_936 + index)
            program.emit(".")
        program.move_to(anchor)

    emit_validated(builder, tape, prefix, accept)
    return builder.render(), tape.render_map()


def generate_trace(
    model_path: Path,
    stage: str,
    output_path: Path | None = None,
) -> tuple[bytes | None, str]:
    prefix = checked_model_prefix(model_path)
    tape = phase1_layout()
    embedding_lane_length = 66
    embedding_lane_count = 96
    embedding_controls = tape.allocate(
        "embedding_controls", 66, "traveling markers at stride two", "embedding"
    )
    embedding_lanes = tape.allocate(
        "embedding_lanes",
        embedding_lane_length * embedding_lane_count,
        f"{embedding_lane_count} byte lanes",
        "embedding",
    )
    rms_lane_length = 264
    rms_lane_count = 192
    rms_controls = tape.allocate(
        "rms_controls", 264, "traveling markers at stride eight", "RMSNorm"
    )
    rms_lanes = tape.allocate(
        "rms_lanes",
        rms_lane_length * rms_lane_count,
        f"{rms_lane_count} byte lanes",
        "RMSNorm",
        alignment=8,
    )
    matrix_nin = 32
    matrix_max_nout = 128
    matrix_lane_count = 144
    matrix_row_stride = 2 * matrix_nin
    matrix_lane_length = matrix_row_stride + 2
    matrix_control_length = matrix_row_stride * matrix_max_nout + 1
    matrix_outer_controls = tape.allocate(
        "matrix32_outer_controls", matrix_control_length,
        "traveling row markers at packed-row stride",
        "32-column packed linear layers", alignment=2,
    )
    matrix_inner_controls = tape.allocate(
        "matrix32_inner_controls", matrix_control_length,
        "traveling column markers at stride two",
        "32-column packed linear layers", alignment=2,
    )
    matrix_scratch_length = (
        matrix_lane_count * matrix_lane_length
        + matrix_row_stride * (matrix_max_nout + 1)
    )
    matrix_scratch = tape.allocate(
        "matrix32_sliding_scratch", matrix_scratch_length,
        f"{matrix_lane_count} overlapping traveling byte lanes",
        "32-column packed linear layers", alignment=2,
    )
    matrix_row_outputs = tape.allocate(
        "matrix32_row_outputs", matrix_row_stride * matrix_max_nout + 8,
        "eight result bytes per row-stride record",
        "32-column packed linear layers", alignment=2,
    )
    matrix_workspace = MatrixWorkspace(
        matrix_outer_controls,
        matrix_inner_controls,
        matrix_scratch,
        matrix_row_outputs,
        matrix_nin,
        matrix_max_nout,
        matrix_lane_count,
    )
    matrix_weight_buffer = tape.allocate(
        "matrix_weight_buffer", 8_192,
        "raw packed int16 tensor bytes", "matrix job", alignment=2,
    )
    matrix_copy_controls = tape.allocate(
        "matrix_copy_controls", 8_193,
        "traveling byte-copy markers", "matrix job", alignment=2,
    )
    matrix_copy_temporary = tape.allocate(
        "matrix_copy_temporary", 8_193,
        "parallel byte-copy temporary lane", "matrix job", alignment=2,
    )
    matrix_job_control = tape.allocate(
        "matrix_job_control", 1, "u8 countdown", "matrix sequence"
    )
    matrix_job_phase = tape.allocate(
        "matrix_job_phase", 1, "u8 ordinal", "matrix sequence"
    )
    matrix128_nin = 128
    matrix128_max_nout = 32
    matrix128_lane_count = 144
    matrix128_row_stride = 2 * matrix128_nin
    matrix128_lane_length = matrix128_row_stride + 2
    matrix128_control_length = matrix128_row_stride * matrix128_max_nout + 1
    matrix128_outer_controls = tape.allocate(
        "matrix128_outer_controls", matrix128_control_length,
        "traveling row markers at packed-row stride",
        "128-column packed linear layer", alignment=2,
    )
    matrix128_inner_controls = tape.allocate(
        "matrix128_inner_controls", matrix128_control_length,
        "traveling column markers at stride two",
        "128-column packed linear layer", alignment=2,
    )
    matrix128_scratch = tape.allocate(
        "matrix128_sliding_scratch",
        matrix128_lane_count * matrix128_lane_length
        + matrix128_row_stride * (matrix128_max_nout + 1),
        f"{matrix128_lane_count} overlapping traveling byte lanes",
        "128-column packed linear layer", alignment=2,
    )
    matrix128_row_outputs = tape.allocate(
        "matrix128_row_outputs",
        matrix128_row_stride * matrix128_max_nout + 8,
        "eight result bytes per row-stride record",
        "128-column packed linear layer", alignment=2,
    )
    matrix128_workspace = MatrixWorkspace(
        matrix128_outer_controls,
        matrix128_inner_controls,
        matrix128_scratch,
        matrix128_row_outputs,
        matrix128_nin,
        matrix128_max_nout,
        matrix128_lane_count,
    )
    attention_control_length = 4 * 64 + 1
    attention_outer_controls = tape.allocate(
        "attention_outer_controls", attention_control_length,
        "traveling head markers", "position-zero attention", alignment=8,
    )
    attention_dot_controls = tape.allocate(
        "attention_dot_controls", attention_control_length,
        "traveling dot markers", "position-zero attention", alignment=8,
    )
    attention_value_controls = tape.allocate(
        "attention_value_controls", attention_control_length,
        "traveling value markers", "position-zero attention", alignment=8,
    )
    attention_lane_count = 384
    attention_scratch = tape.allocate(
        "attention_sliding_scratch",
        attention_lane_count * 72 + 5 * 64,
        f"{attention_lane_count} overlapping byte lanes",
        "position-zero attention", alignment=8,
    )
    attention_trace = tape.allocate(
        "attention_trace", 256,
        "four records of seven Q16.48 words", "trace diagnostic", alignment=8,
    )
    attention_workspace = AttentionWorkspace(
        attention_outer_controls,
        attention_dot_controls,
        attention_value_controls,
        attention_scratch,
        attention_trace,
        attention_lane_count,
    )
    dynamic_span = 8 * 256 + 64
    dynamic_head_controls = tape.allocate(
        "dynamic_attention_head_controls", 4 * 64 + 1,
        "traveling head markers", "runtime causal attention", alignment=8,
    )
    dynamic_sequence_controls = tape.allocate(
        "dynamic_attention_sequence_controls", dynamic_span,
        "traveling sequence markers", "runtime causal attention", alignment=8,
    )
    dynamic_inner_controls = tape.allocate(
        "dynamic_attention_inner_controls", dynamic_span,
        "traveling head-element markers", "runtime causal attention", alignment=8,
    )
    dynamic_active_flags = tape.allocate(
        "dynamic_attention_active_flags", dynamic_span,
        "runtime causal source flags", "runtime causal attention", alignment=8,
    )
    dynamic_q_replica = tape.allocate(
        "dynamic_attention_q_replica", dynamic_span + 256,
        "Q replicated by causal source", "runtime causal attention", alignment=8,
    )
    dynamic_scores = tape.allocate(
        "dynamic_attention_scores", dynamic_span,
        "Q16.48 score records", "runtime causal attention", alignment=8,
    )
    dynamic_weights = tape.allocate(
        "dynamic_attention_weights", dynamic_span,
        "Q16.48 normalized weight records", "runtime causal attention", alignment=8,
    )
    dynamic_lane_count = 512
    dynamic_scratch = tape.allocate(
        "dynamic_attention_scratch",
        dynamic_lane_count * 264 + dynamic_span + 256,
        f"{dynamic_lane_count} overlapping byte lanes",
        "runtime causal attention", alignment=8,
    )
    dynamic_attention_workspace = DynamicAttentionWorkspace(
        dynamic_head_controls,
        dynamic_sequence_controls,
        dynamic_inner_controls,
        dynamic_active_flags,
        dynamic_q_replica,
        dynamic_scores,
        dynamic_weights,
        dynamic_scratch,
        dynamic_lane_count,
    )
    vector128_lane_length = 128 * 8 + 8
    vector128_lane_count = 64
    vector128_controls = tape.allocate(
        "vector128_controls", vector128_lane_length,
        "traveling markers at stride eight", "MLP ReLU", alignment=8,
    )
    vector128_lanes = tape.allocate(
        "vector128_lanes", vector128_lane_length * vector128_lane_count,
        f"{vector128_lane_count} byte lanes", "MLP ReLU", alignment=8,
    )
    sampling_lane_count = 384
    sampling_controls = tape.allocate(
        "sampling_controls", 224,
        "traveling byte/word markers", "softmax and sampling", alignment=8,
    )
    sampling_lanes = tape.allocate(
        "sampling_lanes", 224 * sampling_lane_count,
        f"{sampling_lane_count} byte lanes", "softmax and sampling", alignment=8,
    )
    sampling_trace_token = tape.allocate(
        "sampling_trace_token", 8,
        "selected token as uint64", "trace diagnostic", alignment=8,
    )
    runtime_token_row = tape.allocate(
        "runtime_token_row", 64,
        "32 packed signed-int16 embedding codes", "forward position", alignment=2,
    )
    runtime_position_row = tape.allocate(
        "runtime_position_row", 64,
        "32 packed signed-int16 embedding codes", "forward position", alignment=2,
    )
    runtime_tokenizer_row = tape.allocate(
        "runtime_tokenizer_row", 8,
        "raw tokenizer int64 record", "sample character", alignment=8,
    )
    current_name = tape.allocate(
        "current_name", 8, "up to eight tokenizer bytes", "one sample"
    )
    current_name_length = tape.allocate(
        "current_name_length", 1, "u8 sampled-name length", "one sample"
    )
    sample_names = tape.allocate(
        "sample_names", 20 * 8,
        "20 fixed-width sampled-name records", "complete inference",
    )
    sample_lengths = tape.allocate(
        "sample_lengths", 20, "u8 sampled-name lengths", "complete inference"
    )
    sample_remaining = tape.allocate(
        "sample_remaining", 1, "u8 countdown", "sample loop"
    )
    generation_active = tape.allocate(
        "generation_active", 1, "boolean byte", "one sample"
    )
    positions_remaining = tape.allocate(
        "positions_remaining", 1, "u8 countdown", "one sample"
    )
    sample_hash_hex = tape.allocate(
        "sample_hash_hex", 16, "lowercase hexadecimal bytes", "output formatting"
    )
    logit_hash_hex = tape.allocate(
        "logit_hash_hex", 16, "lowercase hexadecimal bytes", "output formatting"
    )
    step_digits = tape.allocate(
        "step_digits", 20, "unsigned decimal bytes", "output formatting"
    )
    step_digits_length = tape.allocate(
        "step_digits_length", 1, "u8 decimal length", "output formatting"
    )
    gate_result = tape.allocate(
        "gate_result", 1, "boolean byte", "positive-pin comparison"
    )
    sampling_workspace = SamplingWorkspace(
        sampling_controls, sampling_lanes, sampling_lane_count
    )
    output_cell = tape.by_name("output_byte").start
    x = ModelOperations.words(tape.by_name("x").start, 32)
    xn = ModelOperations.words(tape.by_name("xn").start, 32)
    residual = ModelOperations.words(tape.by_name("residual").start, 32)
    q = ModelOperations.words(tape.by_name("q").start, 32)
    k = ModelOperations.words(tape.by_name("k").start, 32)
    v = ModelOperations.words(tape.by_name("v").start, 32)
    attention_out = ModelOperations.words(tape.by_name("attention_out").start, 32)
    temporary = ModelOperations.words(tape.by_name("tmp").start, 128)
    mlp_norm = ModelOperations.words(tape.by_name("mlp_norm").start, 32)
    mlp_hidden = ModelOperations.words(tape.by_name("mlp_hidden").start, 128)
    key_cache = ModelOperations.words(tape.by_name("key_cache").start, 256)
    value_cache = ModelOperations.words(tape.by_name("value_cache").start, 256)
    logits = ModelOperations.words(tape.by_name("logits").start, 27)
    probabilities = ModelOperations.words(tape.by_name("probabilities").start, 27)
    rng_state = [29_936 + index for index in range(8)]
    builder = BrainfuckBuilder(streaming=output_path is not None)

    token_id = tape.by_name("token_id").start
    position = tape.by_name("position").start
    sample_index = tape.by_name("sample_index").start
    step_count = list(
        range(tape.by_name("step_count").start, tape.by_name("step_count").end)
    )
    sample_hash = list(
        range(tape.by_name("sample_hash").start, tape.by_name("sample_hash").end)
    )
    logit_hash = list(
        range(tape.by_name("logit_hash").start, tape.by_name("logit_hash").end)
    )

    def emit_runtime_bytes(program: BrainfuckBuilder, start: int, count: int) -> None:
        anchor = program.pointer
        for cell in range(start, start + count):
            program.move_to(cell)
            program.emit(".")
        program.move_to(anchor)

    def emit_selected_prefix(
        program: BrainfuckBuilder,
        model: ModelOperations,
        length_cell: int,
        buffer_start: int,
        maximum: int,
    ) -> None:
        anchor = program.pointer
        with model.ops.scratch() as match_cell:
            match = match_cell[0]
            for count in range(maximum + 1):
                model.ops.byte_equal_constant(length_cell, count, match)

                def emit_selected(
                    inner: BrainfuckBuilder,
                    selected_count: int = count,
                ) -> None:
                    emit_runtime_bytes(inner, buffer_start, selected_count)

                program.if_nonzero_once(match, emit_selected)
        program.move_to(anchor)

    def store_current_character(
        program: BrainfuckBuilder, model: ModelOperations
    ) -> None:
        anchor = program.pointer
        with model.ops.scratch() as match_cell:
            match = match_cell[0]
            for slot in range(8):
                model.ops.byte_equal_constant(position, slot, match)

                def store_selected(
                    inner: BrainfuckBuilder,
                    destination: int = current_name.start + slot,
                ) -> None:
                    model.ops.copy_byte(runtime_tokenizer_row.start, destination)

                program.if_nonzero_once(match, store_selected)
        program.move_to(anchor)

    def store_current_sample(
        program: BrainfuckBuilder, model: ModelOperations
    ) -> None:
        anchor = program.pointer
        with model.ops.scratch() as match_cell:
            match = match_cell[0]
            for slot in range(20):
                model.ops.byte_equal_constant(sample_index, slot, match)

                def store_selected(
                    inner: BrainfuckBuilder,
                    destination: int = sample_names.start + slot * 8,
                    length_destination: int = sample_lengths.start + slot,
                ) -> None:
                    for offset in range(8):
                        model.ops.copy_byte(
                            current_name.start + offset,
                            destination + offset,
                        )
                    model.ops.copy_byte(
                        current_name_length.start, length_destination
                    )

                program.if_nonzero_once(match, store_selected)
        program.move_to(anchor)

    def emit_forward_position(
        program: BrainfuckBuilder, model: ModelOperations
    ) -> None:
        anchor = program.pointer
        model.select_packed_row(
            token_id,
            1_184,
            27,
            64,
            runtime_token_row.start,
            matrix_copy_controls,
            matrix_copy_temporary,
        )
        model.select_packed_row(
            position,
            2_912,
            8,
            64,
            runtime_position_row.start,
            matrix_copy_controls,
            matrix_copy_temporary,
        )
        model.embedding_from_packed_rows(
            runtime_token_row.start,
            runtime_position_row.start,
            x,
            embedding_controls,
            embedding_lanes,
            embedding_lane_length,
            embedding_lane_count,
        )
        model.rmsnorm(
            x,
            x,
            rms_controls,
            rms_lanes,
            rms_lane_length,
            rms_lane_count,
        )
        model.copy_words(x, residual)
        model.rmsnorm(
            x,
            xn,
            rms_controls,
            rms_lanes,
            rms_lane_length,
            rms_lane_count,
        )
        model.packed_linear_sequence(
            xn,
            ((5_152, q), (7_200, k), (9_248, v)),
            32,
            32,
            matrix_workspace,
            matrix_weight_buffer,
            matrix_copy_controls,
            matrix_copy_temporary,
            matrix_job_control.start,
            matrix_job_phase.start,
        )
        model.store_kv_at_position(
            position, k, v, key_cache, value_cache
        )
        model.attention_dynamic(
            position,
            q,
            key_cache,
            value_cache,
            attention_out,
            dynamic_attention_workspace,
        )
        model.packed_linear_sequence(
            attention_out,
            ((11_296, temporary[:32]),),
            32,
            32,
            matrix_workspace,
            matrix_weight_buffer,
            matrix_copy_controls,
            matrix_copy_temporary,
            matrix_job_control.start,
            matrix_job_phase.start,
        )
        model.vector_add32(
            temporary[:32],
            residual,
            x,
            rms_controls,
            rms_lanes,
            rms_lane_length,
            rms_lane_count,
        )
        model.copy_words(x, residual)
        model.rmsnorm(
            x,
            mlp_norm,
            rms_controls,
            rms_lanes,
            rms_lane_length,
            rms_lane_count,
        )
        model.packed_linear_sequence(
            mlp_norm,
            ((13_344, mlp_hidden),),
            128,
            32,
            matrix_workspace,
            matrix_weight_buffer,
            matrix_copy_controls,
            matrix_copy_temporary,
            matrix_job_control.start,
            matrix_job_phase.start,
        )
        model.relu_in_place(
            mlp_hidden,
            vector128_controls,
            vector128_lanes,
            vector128_lane_length,
            vector128_lane_count,
        )
        model.packed_linear_sequence(
            mlp_hidden,
            ((21_536, temporary[:32]),),
            32,
            128,
            matrix128_workspace,
            matrix_weight_buffer,
            matrix_copy_controls,
            matrix_copy_temporary,
            matrix_job_control.start,
            matrix_job_phase.start,
        )
        model.vector_add32(
            temporary[:32],
            residual,
            x,
            rms_controls,
            rms_lanes,
            rms_lane_length,
            rms_lane_count,
        )
        model.packed_linear_sequence(
            x,
            ((3_424, logits),),
            27,
            32,
            matrix_workspace,
            matrix_weight_buffer,
            matrix_copy_controls,
            matrix_copy_temporary,
            matrix_job_control.start,
            matrix_job_phase.start,
        )
        program.move_to(anchor)

    def emit_one_sample(
        program: BrainfuckBuilder, model: ModelOperations
    ) -> None:
        anchor = program.pointer
        model.ops.clear_word(list(range(current_name.start, current_name.end)))
        program.set_byte(current_name_length.start, 0)
        program.set_byte(token_id, 26)
        program.set_byte(position, 0)
        program.set_byte(positions_remaining.start, GENERATION_BLOCK_SIZE)
        program.set_byte(generation_active.start, 1)
        program.move_to(generation_active.start)
        program.emit("[")

        emit_forward_position(program, model)
        model.observe_words_fnv(logits, logit_hash, sampling_workspace)
        # The release gate emits at most 20 * 8 = 160 steps, so incrementing
        # only the low byte is exact under the generator-time invariant above.
        program.move_to(step_count[0])
        program.emit("+")
        program.move_to(generation_active.start)
        model.temperature_and_softmax27(
            logits, probabilities, sampling_workspace
        )
        model.weighted_choice27(
            probabilities, rng_state, token_id, sampling_workspace
        )
        with model.ops.scratch(3) as flags:
            is_bos, not_bos, exhausted = flags
            model.ops.byte_equal_constant(token_id, 26, is_bos)
            model.ops.is_zero(is_bos, not_bos)

            def stop_on_bos(inner: BrainfuckBuilder) -> None:
                inner.set_byte(generation_active.start, 0)

            program.if_nonzero_once(is_bos, stop_on_bos)

            def append_character(inner: BrainfuckBuilder) -> None:
                model.select_packed_row(
                    token_id,
                    29_728,
                    26,
                    8,
                    runtime_tokenizer_row.start,
                    matrix_copy_controls,
                    matrix_copy_temporary,
                )
                store_current_character(inner, model)
                model.ops.fnv1a_step(sample_hash, runtime_tokenizer_row.start)
                inner.move_to(current_name_length.start)
                inner.emit("+")
                inner.move_to(position)
                inner.emit("+")
                inner.move_to(positions_remaining.start)
                inner.emit("-")
                inner.move_to(not_bos)
                model.ops.is_zero(positions_remaining.start, exhausted)

                def stop_at_limit(limit_branch: BrainfuckBuilder) -> None:
                    limit_branch.set_byte(generation_active.start, 0)

                inner.if_nonzero_once(exhausted, stop_at_limit)
                inner.move_to(not_bos)

            program.if_nonzero_once(not_bos, append_character)

        program.move_to(generation_active.start)
        program.emit("]")

        with model.ops.scratch() as newline_cell:
            model.ops.set_byte(newline_cell[0], ord("\n"))
            model.ops.fnv1a_step(sample_hash, newline_cell[0])
        store_current_sample(program, model)
        model.ops.clear_word(
            [cell for word in key_cache for cell in word]
        )
        model.ops.clear_word(
            [cell for word in value_cache for cell in word]
        )
        program.move_to(anchor)

    def emit_samples(
        program: BrainfuckBuilder,
        model: ModelOperations,
        count: int,
    ) -> None:
        if not 1 <= count <= MAX_SAMPLE_COUNT:
            raise ValueError("sample diagnostic count is outside one through twenty")
        anchor = program.pointer
        model.ops.set_word(sample_hash, 14_695_981_039_346_656_037)
        model.ops.set_word(logit_hash, 14_695_981_039_346_656_037)
        model.ops.clear_word(step_count)
        program.set_byte(sample_index, 0)
        program.set_byte(sample_remaining.start, count)
        program.move_to(sample_remaining.start)
        program.emit("[")
        program.emit("-")
        emit_one_sample(program, model)
        program.move_to(sample_index)
        program.emit("+")
        program.move_to(sample_remaining.start)
        program.emit("]")
        program.move_to(anchor)

    def require_constant(
        program: BrainfuckBuilder,
        model: ModelOperations,
        actual: list[int],
        expected_value: int,
    ) -> None:
        anchor = program.pointer
        with model.ops.scratch(len(actual) + 2) as cells:
            expected = cells[: len(actual)]
            equal, mismatch = cells[len(actual) :]
            model.ops.set_word(expected, expected_value)
            model.ops.word_equal(actual, expected, equal)
            model.ops.is_zero(equal, mismatch)

            def fail(inner: BrainfuckBuilder) -> None:
                inner.set_byte(gate_result.start, 0)

            program.if_nonzero_once(mismatch, fail)
        program.move_to(anchor)

    def emit_sample_line(
        program: BrainfuckBuilder,
        model: ModelOperations,
        index: int,
    ) -> None:
        program.print_constant(f"SAMPLE {index + 1:02d} ".encode("ascii"), output_cell)
        emit_selected_prefix(
            program,
            model,
            sample_lengths.start + index,
            sample_names.start + index * 8,
            8,
        )
        program.print_constant(b"\n", output_cell)

    def emit_release_output(
        program: BrainfuckBuilder, model: ModelOperations
    ) -> None:
        anchor = program.pointer
        program.set_byte(gate_result.start, 1)
        require_constant(
            program, model, sample_hash, 0x0F6B22DA7C9B715B
        )
        require_constant(
            program, model, logit_hash, 0x0610F72F01C199CB
        )
        require_constant(program, model, step_count, 122)

        model.ops.format_hex16(
            sample_hash,
            list(range(sample_hash_hex.start, sample_hash_hex.end)),
        )
        model.ops.format_hex16(
            logit_hash,
            list(range(logit_hash_hex.start, logit_hash_hex.end)),
        )
        model.ops.format_unsigned_decimal(
            step_count,
            step_digits_length.start,
            list(range(step_digits.start, step_digits.end)),
        )

        program.print_constant(b"LANE brainfuck sample_hash=", output_cell)
        emit_runtime_bytes(program, sample_hash_hex.start, 16)
        program.print_constant(b" logits_hash=", output_cell)
        emit_runtime_bytes(program, logit_hash_hex.start, 16)
        program.print_constant(b" steps=", output_cell)
        emit_selected_prefix(
            program,
            model,
            step_digits_length.start,
            step_digits.start,
            20,
        )
        program.print_constant(b"\n", output_cell)
        for index in range(MAX_SAMPLE_COUNT):
            emit_sample_line(program, model, index)

        program.print_constant(b"BF_GATE=", output_cell)
        with model.ops.scratch(2) as flags:
            pass_flag, fail_flag = flags
            model.ops.nonzero(gate_result.start, pass_flag)
            model.ops.is_zero(gate_result.start, fail_flag)

            def emit_pass(inner: BrainfuckBuilder) -> None:
                inner.print_constant(b"PASS\n\n", output_cell)

            def emit_fail(inner: BrainfuckBuilder) -> None:
                inner.print_constant(b"FAIL\n\n", output_cell)

            program.if_nonzero_once(pass_flag, emit_pass)
            program.if_nonzero_once(fail_flag, emit_fail)
        program.move_to(anchor)

    def emit_runtime_inference(
        program: BrainfuckBuilder,
        model: ModelOperations,
        sample_count: int,
        release_output: bool,
    ) -> None:
        anchor = program.pointer
        emit_samples(program, model, sample_count)
        if release_output:
            emit_release_output(program, model)
        else:
            emit_sample_line(program, model, 0)
        program.move_to(anchor)

    def accept(program: BrainfuckBuilder) -> None:
        anchor = program.pointer
        model = ModelOperations(program, tape)
        if stage == "name0":
            emit_runtime_inference(program, model, 1, False)
            program.move_to(anchor)
            return
        if stage == "release":
            emit_runtime_inference(program, model, MAX_SAMPLE_COUNT, True)
            program.move_to(anchor)
            return
        if stage == "boundary0":
            model.ops.set_word(rng_state, 0)
            emit_samples(program, model, 1)
            program.print_constant(b"BFBD", output_cell)
            emit_runtime_bytes(program, sample_hash[0], 8)
            emit_runtime_bytes(program, logit_hash[0], 8)
            emit_runtime_bytes(program, step_count[0], 4)
            emit_runtime_bytes(program, sample_lengths.start, 1)
            emit_runtime_bytes(program, sample_names.start, 8)
            program.move_to(anchor)
            return
        model.embedding_bos_position_zero(
            x,
            embedding_controls,
            embedding_lanes,
            embedding_lane_length,
            embedding_lane_count,
        )
        if stage == "x0pre":
            model.emit_raw_words(TRACE_STAGES[stage], x, output_cell)
        else:
            model.rmsnorm(
                x,
                x,
                rms_controls,
                rms_lanes,
                rms_lane_length,
                rms_lane_count,
            )
            if stage == "x0":
                model.emit_raw_words(TRACE_STAGES[stage], x, output_cell)
            else:
                model.copy_words(x, residual)
                model.rmsnorm(
                    x,
                    xn,
                    rms_controls,
                    rms_lanes,
                    rms_lane_length,
                    rms_lane_count,
                )
                if stage == "xn":
                    model.emit_raw_words(TRACE_STAGES[stage], xn, output_cell)
                elif stage in (
                    "qkv", "attention", "ao", "xmid", "xnm", "h1pre",
                    "h1relu", "xout", "logits", "aodynamic", "sample0"
                ):
                    model.packed_linear_sequence(
                        xn,
                        ((5_152, q), (7_200, k), (9_248, v)),
                        32,
                        32,
                        matrix_workspace,
                        matrix_weight_buffer,
                        matrix_copy_controls,
                        matrix_copy_temporary,
                        matrix_job_control.start,
                        matrix_job_phase.start,
                    )
                    if stage == "qkv":
                        qkv = [word for triple in zip(q, k, v, strict=True) for word in triple]
                        model.emit_raw_words(TRACE_STAGES[stage], qkv, output_cell)
                    elif stage == "aodynamic":
                        model.copy_words(k, key_cache[:32])
                        model.copy_words(v, value_cache[:32])
                        model.attention_dynamic(
                            tape.by_name("position").start,
                            q,
                            key_cache,
                            value_cache,
                            attention_out,
                            dynamic_attention_workspace,
                        )
                        model.emit_raw_words(
                            TRACE_STAGES[stage], attention_out, output_cell
                        )
                    else:
                        attention_values = model.attention_position_zero(
                            q,
                            k,
                            v,
                            key_cache[:32],
                            value_cache[:32],
                            attention_out,
                            attention_workspace,
                        )
                        if stage == "attention":
                            model.emit_raw_words(
                                TRACE_STAGES[stage], attention_values, output_cell
                            )
                        elif stage == "ao":
                            model.emit_raw_words(
                                TRACE_STAGES[stage], attention_out, output_cell
                            )
                        else:
                            model.packed_linear_sequence(
                                attention_out,
                                ((11_296, temporary[:32]),),
                                32,
                                32,
                                matrix_workspace,
                                matrix_weight_buffer,
                                matrix_copy_controls,
                                matrix_copy_temporary,
                                matrix_job_control.start,
                                matrix_job_phase.start,
                            )
                            model.vector_add32(
                                temporary[:32],
                                residual,
                                x,
                                rms_controls,
                                rms_lanes,
                                rms_lane_length,
                                rms_lane_count,
                            )
                            if stage == "xmid":
                                model.emit_raw_words(
                                    TRACE_STAGES[stage], x, output_cell
                                )
                            else:
                                model.copy_words(x, residual)
                                model.rmsnorm(
                                    x,
                                    mlp_norm,
                                    rms_controls,
                                    rms_lanes,
                                    rms_lane_length,
                                    rms_lane_count,
                                )
                                if stage == "xnm":
                                    model.emit_raw_words(
                                        TRACE_STAGES[stage], mlp_norm, output_cell
                                    )
                                else:
                                    model.packed_linear_sequence(
                                        mlp_norm,
                                        ((13_344, mlp_hidden),),
                                        128,
                                        32,
                                        matrix_workspace,
                                        matrix_weight_buffer,
                                        matrix_copy_controls,
                                        matrix_copy_temporary,
                                        matrix_job_control.start,
                                        matrix_job_phase.start,
                                    )
                                    if stage == "h1pre":
                                        model.emit_raw_words(
                                            TRACE_STAGES[stage],
                                            mlp_hidden,
                                            output_cell,
                                        )
                                    else:
                                        model.relu_in_place(
                                            mlp_hidden,
                                            vector128_controls,
                                            vector128_lanes,
                                            vector128_lane_length,
                                            vector128_lane_count,
                                        )
                                        if stage == "h1relu":
                                            model.emit_raw_words(
                                                TRACE_STAGES[stage],
                                                mlp_hidden,
                                                output_cell,
                                            )
                                        else:
                                            model.packed_linear_sequence(
                                                mlp_hidden,
                                                ((21_536, temporary[:32]),),
                                                32,
                                                128,
                                                matrix128_workspace,
                                                matrix_weight_buffer,
                                                matrix_copy_controls,
                                                matrix_copy_temporary,
                                                matrix_job_control.start,
                                                matrix_job_phase.start,
                                            )
                                            model.vector_add32(
                                                temporary[:32],
                                                residual,
                                                x,
                                                rms_controls,
                                                rms_lanes,
                                                rms_lane_length,
                                                rms_lane_count,
                                            )
                                            if stage == "xout":
                                                model.emit_raw_words(
                                                    TRACE_STAGES[stage],
                                                    x,
                                                    output_cell,
                                                )
                                            else:
                                                model.packed_linear_sequence(
                                                    x,
                                                    ((3_424, logits),),
                                                    27,
                                                    32,
                                                    matrix_workspace,
                                                    matrix_weight_buffer,
                                                    matrix_copy_controls,
                                                    matrix_copy_temporary,
                                                    matrix_job_control.start,
                                                    matrix_job_phase.start,
                                                )
                                                if stage == "logits":
                                                    model.emit_raw_words(
                                                        TRACE_STAGES[stage],
                                                        logits,
                                                        output_cell,
                                                    )
                                                else:
                                                    model.temperature_and_softmax27(
                                                        logits,
                                                        probabilities,
                                                        sampling_workspace,
                                                    )
                                                    model.weighted_choice27(
                                                        probabilities,
                                                        rng_state,
                                                        tape.by_name("token_id").start,
                                                        sampling_workspace,
                                                    )
                                                    model.ops.clear_word(
                                                        list(
                                                            range(
                                                                sampling_trace_token.start,
                                                                sampling_trace_token.end,
                                                            )
                                                        )
                                                    )
                                                    model.ops.copy_byte(
                                                        tape.by_name("token_id").start,
                                                        sampling_trace_token.start,
                                                    )
                                                    model.emit_raw_words(
                                                        TRACE_STAGES[stage],
                                                        [
                                                            *probabilities,
                                                            list(
                                                                range(
                                                                    sampling_trace_token.start,
                                                                    sampling_trace_token.end,
                                                                )
                                                            ),
                                                            rng_state,
                                                        ],
                                                        output_cell,
                                                    )
                else:  # pragma: no cover - argparse prevents this
                    raise AssertionError(stage)
        program.move_to(anchor)

    emit_validated(builder, tape, prefix, accept)
    if output_path is not None:
        builder.write(output_path)
        return None, tape.render_map()
    return builder.render(), tape.render_map()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("validation", "decode", "trace", "release"), required=True
    )
    parser.add_argument("--stage", choices=tuple(TRACE_STAGES))
    parser.add_argument("--model", type=Path, default=CANONICAL_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map", dest="map_path", type=Path, required=True)
    arguments = parser.parse_args()

    if arguments.mode == "validation":
        source, tape_map = generate_validation(arguments.model)
    elif arguments.mode == "decode":
        source, tape_map = generate_decode(arguments.model)
    elif arguments.mode == "trace":
        if arguments.stage is None:
            parser.error("--mode trace requires --stage")
        source, tape_map = generate_trace(
            arguments.model, arguments.stage, arguments.output
        )
    elif arguments.mode == "release":
        if arguments.stage is not None:
            parser.error("--mode release does not accept --stage")
        source, tape_map = generate_trace(
            arguments.model, "release", arguments.output
        )
    else:  # pragma: no cover - argparse makes this unreachable
        raise AssertionError(arguments.mode)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    if source is not None:
        arguments.output.write_bytes(source)
    arguments.map_path.parent.mkdir(parents=True, exist_ok=True)
    arguments.map_path.write_text(tape_map, encoding="utf-8")
    print(f"generated={arguments.output} bytes={arguments.output.stat().st_size}")
    print(f"sha256={file_sha256(arguments.output)}")
    print(f"tape_map={arguments.map_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
