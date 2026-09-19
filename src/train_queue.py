#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Fixed-address byte queues used by the Phase 2 runtime loops."""

from __future__ import annotations

from bfgen import BrainfuckBuilder
from layout import Region


def _validate(region: Region, stride: int) -> None:
    if stride <= 0 or region.length < stride:
        raise ValueError("queue needs at least one positive-stride record")
    if region.length % stride:
        raise ValueError("queue region is not an exact record multiple")


def emit_shift_left(
    builder: BrainfuckBuilder,
    region: Region,
    stride: int,
) -> None:
    """Discard the first record and move all following bytes toward start."""
    _validate(region, stride)
    anchor = builder.pointer
    # A semantics-neutral cell run keeps this generic queue idiom delimited
    # after the runner coalesces adjacent pointer moves across macro calls.
    builder.emit("+-")
    if region.length > stride:
        builder.move_to(region.start + stride)
        for source in range(region.start + stride, region.end):
            builder.move_byte(source, source - stride)
            if source + 1 < region.end:
                builder.move_to(source + 1)
    builder.move_to(region.end - stride)
    for offset, cell in enumerate(range(region.end - stride, region.end)):
        builder.clear_here()
        if offset + 1 < stride:
            builder.move_to(cell + 1)
    builder.move_to(anchor)
    builder.emit("+-")
    if builder.pointer != anchor:
        raise AssertionError("left queue shift changed its generation anchor")


def emit_shift_right(
    builder: BrainfuckBuilder,
    region: Region,
    stride: int,
) -> None:
    """Discard the last record and move all preceding bytes toward end."""
    _validate(region, stride)
    anchor = builder.pointer
    builder.emit("+-")
    if region.length > stride:
        builder.move_to(region.end - stride - 1)
        for source in range(region.end - stride - 1, region.start - 1, -1):
            builder.move_byte(source, source + stride)
            if source > region.start:
                builder.move_to(source - 1)
    builder.move_to(region.start)
    for offset, cell in enumerate(range(region.start, region.start + stride)):
        builder.clear_here()
        if offset + 1 < stride:
            builder.move_to(cell + 1)
    builder.move_to(anchor)
    builder.emit("+-")
    if builder.pointer != anchor:
        raise AssertionError("right queue shift changed its generation anchor")
