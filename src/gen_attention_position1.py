#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Generate the isolated position-one causal-attention regression program."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bfgen import BrainfuckBuilder
from layout import phase1_layout
from modelops import DynamicAttentionWorkspace, ModelOperations


TRACE = ROOT / "reference/trace.txt"
TRACE_SHA256 = "892e969f2c911afac7d5536b2d003a68d79aebcf3c65822515c2ff33c0775e37"
TRACE_STAGE = 13


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def trace_vector(position: int, name: str, count: int) -> list[int]:
    indexed: list[tuple[int, int]] = []
    for line in TRACE.read_text("ascii").splitlines():
        fields = line.split()
        if (
            len(fields) == 7
            and fields[0:4] == ["T", "0", str(position), name]
        ):
            indexed.append((int(fields[4], 10), int(fields[6], 10)))
    indexed.sort()
    if [index for index, _ in indexed] != list(range(count)):
        raise ValueError(f"missing {name} trace at position {position}")
    return [value for _, value in indexed]


def generate(output_path: Path) -> tuple[str, int]:
    if file_sha256(TRACE) != TRACE_SHA256:
        raise ValueError("reference/trace.txt SHA-256 mismatch")

    tape = phase1_layout()
    dynamic_span = 8 * 256 + 64
    head_controls = tape.allocate(
        "probe_attention_head_controls",
        4 * 64 + 1,
        "traveling head markers",
        "position-one attention probe",
        alignment=8,
    )
    sequence_controls = tape.allocate(
        "probe_attention_sequence_controls",
        dynamic_span,
        "traveling sequence markers",
        "position-one attention probe",
        alignment=8,
    )
    inner_controls = tape.allocate(
        "probe_attention_inner_controls",
        dynamic_span,
        "traveling head-element markers",
        "position-one attention probe",
        alignment=8,
    )
    active_flags = tape.allocate(
        "probe_attention_active_flags",
        dynamic_span,
        "runtime causal source flags",
        "position-one attention probe",
        alignment=8,
    )
    q_replica = tape.allocate(
        "probe_attention_q_replica",
        dynamic_span + 256,
        "Q replicated by causal source",
        "position-one attention probe",
        alignment=8,
    )
    scores = tape.allocate(
        "probe_attention_scores",
        dynamic_span,
        "Q16.48 score records",
        "position-one attention probe",
        alignment=8,
    )
    weights = tape.allocate(
        "probe_attention_weights",
        dynamic_span,
        "Q16.48 normalized weight records",
        "position-one attention probe",
        alignment=8,
    )
    lane_count = 512
    scratch = tape.allocate(
        "probe_attention_scratch",
        lane_count * 264 + dynamic_span + 256,
        "overlapping traveling byte lanes",
        "position-one attention probe",
        alignment=8,
    )
    workspace = DynamicAttentionWorkspace(
        head_controls,
        sequence_controls,
        inner_controls,
        active_flags,
        q_replica,
        scores,
        weights,
        scratch,
        lane_count,
    )

    builder = BrainfuckBuilder(streaming=True)
    model = ModelOperations(builder, tape)
    q = ModelOperations.words(tape.by_name("q").start, 32)
    key_cache = ModelOperations.words(tape.by_name("key_cache").start, 256)
    value_cache = ModelOperations.words(tape.by_name("value_cache").start, 256)
    attention_out = ModelOperations.words(
        tape.by_name("attention_out").start, 32
    )
    q_values = trace_vector(1, "q", 32)
    key_values = (trace_vector(0, "k", 32), trace_vector(1, "k", 32))
    value_values = (trace_vector(0, "v", 32), trace_vector(1, "v", 32))
    for word, value in zip(q, q_values, strict=True):
        model.ops.set_word(word, value)
    for slot in range(2):
        cache_start = slot * 32
        for word, value in zip(
            key_cache[cache_start : cache_start + 32],
            key_values[slot],
            strict=True,
        ):
            model.ops.set_word(word, value)
        for word, value in zip(
            value_cache[cache_start : cache_start + 32],
            value_values[slot],
            strict=True,
        ):
            model.ops.set_word(word, value)

    position = tape.by_name("position").start
    builder.set_byte(position, 1)
    model.attention_dynamic(
        position,
        q,
        key_cache,
        value_cache,
        attention_out,
        workspace,
    )
    model.emit_raw_words(
        TRACE_STAGE,
        attention_out,
        tape.by_name("output_byte").start,
    )
    tape_map = tape.render_map()
    builder.write(output_path)
    return tape_map, tape.regions[-1].end


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map", dest="map_path", required=True, type=Path)
    arguments = parser.parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    tape_map, high_water = generate(arguments.output)
    arguments.map_path.parent.mkdir(parents=True, exist_ok=True)
    arguments.map_path.write_text(tape_map, encoding="ascii")
    print(f"generated={arguments.output} bytes={arguments.output.stat().st_size}")
    print(f"sha256={file_sha256(arguments.output)}")
    print(f"allocated_high_water_exclusive={high_water}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
