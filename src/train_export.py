#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Brainfuck-resident MGW v1 checkpoint serialization for Phase 2."""

from __future__ import annotations

from dataclasses import dataclass
import struct
from collections.abc import Sequence

from bfgen import BrainfuckBuilder
from bfops import BFOperations, StridedScratchPool, Word
from layout import Region
from trainops import PARAMETER_COUNT, PARAMETER_TENSORS


MGW_BYTES = 115_576
MGW_PREFIX_BYTES = 1_184
TOKENIZER_BYTES = 26
MGW_MAGIC = b"MGW\0"
MGW_VERSION = 1
MGW_ENDIAN_TAG = 0x01020304
MGW_HEADER = struct.Struct("<4sIIIQQ32s")
MGW_CONFIG = struct.Struct("<16i")
MGW_INDEX = struct.Struct("<64sQQIIII")

MGW_CONFIG_VALUES = (32, 4, 4, 8, 1, 128, 27, 8, 0, 0, 0, 0, 0, 0, 0, 0)
MGW_TENSORS = (
    ("wte", 864, 2, 27, 32),
    ("wpe", 256, 2, 8, 32),
    ("lm_head", 864, 2, 27, 32),
    ("layers.0.attn_wq", 1_024, 2, 32, 32),
    ("layers.0.attn_wk", 1_024, 2, 32, 32),
    ("layers.0.attn_wv", 1_024, 2, 32, 32),
    ("layers.0.attn_wo", 1_024, 2, 32, 32),
    ("layers.0.mlp_fc1", 4_096, 2, 128, 32),
    ("layers.0.mlp_fc2", 4_096, 2, 32, 128),
    ("tokenizer.uchars", TOKENIZER_BYTES, 1, TOKENIZER_BYTES, 0),
    ("rng.state", 1, 1, 1, 0),
)

if tuple((name, count) for name, count, *_ in MGW_TENSORS[:9]) != PARAMETER_TENSORS:
    raise AssertionError("MGW tensor table differs from training parameters")
if sum(count for _, count, *_ in MGW_TENSORS[:9]) != PARAMETER_COUNT:
    raise AssertionError("MGW weight count differs")


def mgw_prefix() -> bytes:
    """Build the fixed MGW header, config, and tensor index from schema pins."""
    index_offset = MGW_HEADER.size + MGW_CONFIG.size
    data_offset = index_offset + len(MGW_TENSORS) * MGW_INDEX.size
    header = MGW_HEADER.pack(
        MGW_MAGIC,
        MGW_VERSION,
        MGW_ENDIAN_TAG,
        len(MGW_TENSORS),
        index_offset,
        data_offset,
        bytes(32),
    )
    config = MGW_CONFIG.pack(*MGW_CONFIG_VALUES)
    index = bytearray()
    following = data_offset
    for name, count, dimensions, shape0, shape1 in MGW_TENSORS:
        index.extend(
            MGW_INDEX.pack(
                name.encode("ascii"),
                count,
                following,
                dimensions,
                shape0,
                shape1,
                0,
            )
        )
        following += count * 8
    result = header + config + bytes(index)
    if len(result) != MGW_PREFIX_BYTES or following != MGW_BYTES:
        raise AssertionError("MGW v1 schema geometry differs")
    return result


@dataclass(frozen=True)
class ExportWorkspace:
    """Traveling-loop state used to round one contiguous parameter block."""

    controls: Region
    scratch: Region
    max_count: int
    lane_count: int

    @property
    def lane_length(self) -> int:
        return self.max_count * 8 + 8


class TrainingExportOperations:
    """Serialize runtime training state without changing in-memory values."""

    # Eight output lanes, one saturation flag, and the measured 56-lane peak
    # of the nested exact rounding operation.
    ROUND_LANES = 65

    def __init__(
        self,
        builder: BrainfuckBuilder,
        operations: BFOperations,
    ) -> None:
        self.builder = builder
        self.ops = operations

    @staticmethod
    def _validate_parameters(parameters: Sequence[Word]) -> None:
        if len(parameters) != PARAMETER_COUNT:
            raise ValueError("checkpoint parameter count differs")
        cells = [cell for word in parameters for cell in word]
        if any(len(word) != 8 for word in parameters):
            raise ValueError("checkpoint parameters must be Q16.48 words")
        if cells != list(range(cells[0], cells[0] + len(cells))):
            raise ValueError("checkpoint parameters must be contiguous")

    def _emit_raw_parameters(self, parameters: Sequence[Word]) -> None:
        for word in parameters:
            for cell in word:
                self.builder.move_to(cell)
                self.builder.emit(".")

    def _emit_rounded_block(
        self,
        parameters: Sequence[Word],
        workspace: ExportWorkspace,
    ) -> None:
        count = len(parameters)
        if not 1 <= count <= workspace.max_count:
            raise ValueError("F12 export block exceeds its workspace")
        if workspace.controls.length < workspace.lane_length:
            raise ValueError("F12 export controls are too short")
        if workspace.lane_count < self.ROUND_LANES:
            raise ValueError("F12 export has too few scratch lanes")
        if workspace.scratch.length != (
            workspace.lane_count * workspace.lane_length
        ):
            raise ValueError("invalid F12 export traveling scratch")

        pool = StridedScratchPool(
            workspace.scratch.start,
            workspace.lane_length,
            workspace.lane_count,
        )
        rounded = pool.allocate(8)
        saturated = pool.allocate(1)[0]
        traveling = BFOperations(self.builder, pool)

        self.builder.move_to(workspace.controls.start)
        for _ in range(count):
            self.builder.emit("+" + ">" * 8)
            self.builder.pointer += 8
        sentinel = workspace.controls.start + count * 8
        self.builder.move_to(workspace.controls.start)
        self.builder.emit("[")
        self.builder.emit("-")
        traveling.round_f12_export(parameters[0], rounded, saturated)
        for cell in rounded:
            self.builder.move_to(cell)
            self.builder.emit(".")
        self.builder.move_to(workspace.controls.start + 8)
        self.builder.emit("]")
        self.builder.pointer = sentinel

    def _emit_rounded_parameters(
        self,
        parameters: Sequence[Word],
        workspace: ExportWorkspace,
    ) -> None:
        for offset in range(0, len(parameters), workspace.max_count):
            self._emit_rounded_block(
                parameters[offset : offset + workspace.max_count],
                workspace,
            )

    def _emit_tokenizer(
        self,
        tokenizer_seen: Region,
        output_cell: int,
    ) -> None:
        if tokenizer_seen.length != 256:
            raise ValueError("tokenizer presence map must have 256 bytes")
        with self.ops.scratch() as cells:
            active = cells[0]
            for candidate in range(1, 256):
                self.ops.nonzero(tokenizer_seen.start + candidate, active)

                def emit_character(
                    program: BrainfuckBuilder,
                    value: int = candidate,
                ) -> None:
                    program.set_byte(output_cell, value)
                    program.move_to(output_cell)
                    program.emit(".")
                    program.clear_here()
                    program.emit(".......")
                    program.move_to(active)

                self.builder.if_nonzero_once(active, emit_character)

    def emit_payload(
        self,
        parameters: Sequence[Word],
        tokenizer_seen: Region,
        rng_state: Word,
        output_cell: int,
        *,
        f12: bool,
        workspace: ExportWorkspace | None = None,
    ) -> None:
        """Emit one complete 115,576-byte MGW image from runtime state."""
        self._validate_parameters(parameters)
        if len(rng_state) != 8:
            raise ValueError("checkpoint RNG state must be u64")
        if f12 and workspace is None:
            raise ValueError("F12 export requires traveling workspace")

        anchor = self.builder.pointer
        self.builder.print_constant(mgw_prefix(), output_cell)
        if f12:
            assert workspace is not None
            self._emit_rounded_parameters(parameters, workspace)
        else:
            self._emit_raw_parameters(parameters)
        self._emit_tokenizer(tokenizer_seen, output_cell)
        for cell in rng_state:
            self.builder.move_to(cell)
            self.builder.emit(".")
        self.builder.move_to(anchor)
        if self.builder.pointer != anchor:
            raise AssertionError("checkpoint export changed its generation anchor")
