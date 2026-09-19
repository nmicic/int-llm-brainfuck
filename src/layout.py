#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Checked, typed tape allocation for generated Brainfuck programs."""

from __future__ import annotations

from dataclasses import dataclass


TAPE_CELLS = 4_194_304
MODEL_BYTES = 29_944


@dataclass(frozen=True)
class Region:
    name: str
    start: int
    length: int
    value_type: str
    lifetime: str

    @property
    def end(self) -> int:
        return self.start + self.length


class TapeAllocator:
    """Monotonic allocator with explicit reservations and overlap checks."""

    def __init__(self, cells: int = TAPE_CELLS) -> None:
        self.cells = cells
        self.cursor = 0
        self.regions: list[Region] = []

    def reserve(
        self,
        name: str,
        start: int,
        length: int,
        value_type: str,
        lifetime: str,
    ) -> Region:
        if not name or length <= 0 or start < 0 or start + length > self.cells:
            raise ValueError(f"invalid tape reservation {name!r}")
        candidate = Region(name, start, length, value_type, lifetime)
        for region in self.regions:
            if candidate.start < region.end and region.start < candidate.end:
                raise ValueError(f"tape overlap: {candidate.name} and {region.name}")
            if candidate.name == region.name:
                raise ValueError(f"duplicate tape region: {candidate.name}")
        self.regions.append(candidate)
        self.regions.sort(key=lambda item: item.start)
        self.cursor = max(self.cursor, candidate.end)
        return candidate

    def align(self, alignment: int) -> None:
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("alignment must be a positive power of two")
        self.cursor = (self.cursor + alignment - 1) & -alignment
        if self.cursor > self.cells:
            raise ValueError("aligned cursor is outside the tape")

    def allocate(
        self,
        name: str,
        length: int,
        value_type: str,
        lifetime: str,
        *,
        alignment: int = 1,
    ) -> Region:
        self.align(alignment)
        return self.reserve(name, self.cursor, length, value_type, lifetime)

    def by_name(self, name: str) -> Region:
        for region in self.regions:
            if region.name == name:
                return region
        raise KeyError(name)

    def validate(self) -> None:
        ordered = sorted(self.regions, key=lambda item: item.start)
        for left, right in zip(ordered, ordered[1:]):
            if left.end > right.start:
                raise ValueError(f"tape overlap: {left.name} and {right.name}")
        if ordered and ordered[-1].end > self.cells:
            raise ValueError("tape allocation exceeds machine profile")

    def render_map(self, title: str = "Phase 1 Brainfuck tape map") -> str:
        self.validate()
        lines = [
            f"# {title}",
            f"tape_cells={self.cells}",
            "name\tstart\tend_exclusive\tlength\ttype\tlifetime",
        ]
        for region in sorted(self.regions, key=lambda item: item.start):
            lines.append(
                f"{region.name}\t{region.start}\t{region.end}\t{region.length}"
                f"\t{region.value_type}\t{region.lifetime}"
            )
        high = max((region.end for region in self.regions), default=0)
        lines.append(f"allocated_high_water_exclusive={high}")
        return "\n".join(lines) + "\n"


def phase1_layout() -> TapeAllocator:
    tape = TapeAllocator()
    tape.reserve(
        "mgwi_image",
        0,
        MODEL_BYTES,
        "raw bytes; F12=int16, metadata=int64",
        "entire inference",
    )
    tape.align(32_768)
    tape.allocate("model_error", 1, "boolean byte", "model validation")
    tape.allocate("valid_path", 1, "boolean byte", "model validation")
    tape.allocate("output_byte", 1, "byte", "formatting")
    tape.allocate("borrowed_payload_save", 1, "byte", "model validation")
    tape.allocate("token_id", 1, "u8", "sampling")
    tape.allocate("position", 1, "u8", "sampling")
    tape.allocate("sample_index", 1, "u8", "sampling")
    tape.allocate("step_count", 4, "u32 little-endian", "sampling")
    tape.allocate("sample_hash", 8, "u64 little-endian", "sampling")
    tape.allocate("logit_hash", 8, "u64 little-endian", "sampling")
    tape.align(8)
    tape.allocate("x", 32 * 8, "32 x Q16.48", "forward position")
    tape.allocate("tmp", 128 * 8, "128 x Q16.48", "forward position")
    tape.allocate("residual", 32 * 8, "32 x Q16.48", "forward layer")
    tape.allocate("xn", 32 * 8, "32 x Q16.48", "forward layer")
    tape.allocate("q", 32 * 8, "32 x Q16.48", "forward layer")
    tape.allocate("k", 32 * 8, "32 x Q16.48", "forward layer")
    tape.allocate("v", 32 * 8, "32 x Q16.48", "forward layer")
    tape.allocate("attention_out", 32 * 8, "32 x Q16.48", "forward layer")
    tape.allocate("attention_logits", 8 * 8, "8 x Q16.48", "attention head")
    tape.allocate("mlp_norm", 32 * 8, "32 x Q16.48", "forward layer")
    tape.allocate("mlp_hidden", 128 * 8, "128 x Q16.48", "forward layer")
    tape.allocate("logits", 27 * 8, "27 x Q16.48", "sampling position")
    tape.allocate("probabilities", 27 * 8, "27 x Q16.48", "sampling position")
    tape.allocate("key_cache", 8 * 32 * 8, "8 x 32 Q16.48", "sample")
    tape.allocate("value_cache", 8 * 32 * 8, "8 x 32 Q16.48", "sample")
    tape.allocate("arith_a", 16, "signed 128-bit little-endian", "primitive scratch")
    tape.allocate("arith_b", 16, "signed 128-bit little-endian", "primitive scratch")
    tape.allocate("arith_result", 16, "signed 128-bit little-endian", "primitive scratch")
    tape.allocate("arith_scratch", 4096, "typed byte scratch", "primitive calls")
    tape.validate()
    return tape
