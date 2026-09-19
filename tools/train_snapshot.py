#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Parse and validate the pinned little-endian Phase 2 training snapshots."""

from __future__ import annotations

import argparse
import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path


MAGIC = b"BFS2"
VERSION = 1
SCHEDULE_DENOMINATOR = 5_000
HEADER = struct.Struct("<4s7IqQqqqII")
ARRAY_HEADER = struct.Struct("<IIQ")
ARRAY_KINDS = (1, 2, 3, 4)
STAGES = {1: "forward", 2: "gradients", 3: "post-step"}
TENSORS = (
    ("wte", 864),
    ("wpe", 256),
    ("lm_head", 864),
    ("layers.0.attn_wq", 1_024),
    ("layers.0.attn_wk", 1_024),
    ("layers.0.attn_wv", 1_024),
    ("layers.0.attn_wo", 1_024),
    ("layers.0.mlp_fc1", 4_096),
    ("layers.0.mlp_fc2", 4_096),
)
PARAMETER_COUNT = sum(count for _, count in TENSORS)
ARRAY_COUNT = len(TENSORS) * len(ARRAY_KINDS)
SNAPSHOT_BYTES = (
    HEADER.size
    + ARRAY_COUNT * ARRAY_HEADER.size
    + len(ARRAY_KINDS) * PARAMETER_COUNT * 8
)


@dataclass(frozen=True)
class SnapshotArray:
    tensor_index: int
    kind: int
    elements: int
    sha256: str
    nonzero_values: int


@dataclass(frozen=True)
class Snapshot:
    path: Path
    stage: int
    completed_steps: int
    sequence_length: int
    loss: int
    rng_state: int
    beta1_pow: int
    beta2_pow: int
    learning_rate: int
    sha256: str
    arrays: tuple[SnapshotArray, ...]


def parse(path: Path) -> Snapshot:
    data = path.read_bytes()
    if len(data) != SNAPSHOT_BYTES:
        raise ValueError(f"{path}: size {len(data)}, expected {SNAPSHOT_BYTES}")
    (
        magic,
        version,
        stage,
        completed_steps,
        sequence_length,
        tensor_count,
        parameter_count,
        array_count,
        loss,
        rng_state,
        beta1_pow,
        beta2_pow,
        learning_rate,
        schedule_denominator,
        reserved,
    ) = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION:
        raise ValueError(f"{path}: invalid snapshot magic/version")
    if stage not in STAGES:
        raise ValueError(f"{path}: invalid stage {stage}")
    if not 1 <= sequence_length <= 8:
        raise ValueError(f"{path}: invalid sequence length")
    if (tensor_count, parameter_count, array_count) != (
        len(TENSORS),
        PARAMETER_COUNT,
        ARRAY_COUNT,
    ):
        raise ValueError(f"{path}: schema counts differ")
    if schedule_denominator != SCHEDULE_DENOMINATOR or reserved != 0:
        raise ValueError(f"{path}: schedule/reserved field differs")
    if stage in (1, 2) and (completed_steps != 0 or learning_rate != 0):
        raise ValueError(f"{path}: pre-update boundary fields differ")
    if stage == 3 and (completed_steps < 1 or learning_rate <= 0):
        raise ValueError(f"{path}: post-step boundary fields differ")

    offset = HEADER.size
    arrays: list[SnapshotArray] = []
    for tensor_index, (_, expected_count) in enumerate(TENSORS):
        for kind in ARRAY_KINDS:
            actual_tensor, actual_kind, count = ARRAY_HEADER.unpack_from(data, offset)
            offset += ARRAY_HEADER.size
            if (actual_tensor, actual_kind, count) != (
                tensor_index,
                kind,
                expected_count,
            ):
                raise ValueError(f"{path}: array record order/count differs")
            payload = data[offset : offset + count * 8]
            arrays.append(
                SnapshotArray(
                    tensor_index=tensor_index,
                    kind=kind,
                    elements=count,
                    sha256=hashlib.sha256(payload).hexdigest(),
                    nonzero_values=sum(
                        value[0] != 0 for value in struct.iter_unpack("<q", payload)
                    ),
                )
            )
            offset += len(payload)
    if offset != len(data):
        raise ValueError(f"{path}: trailing bytes")
    return Snapshot(
        path=path,
        stage=stage,
        completed_steps=completed_steps,
        sequence_length=sequence_length,
        loss=loss,
        rng_state=rng_state,
        beta1_pow=beta1_pow,
        beta2_pow=beta2_pow,
        learning_rate=learning_rate,
        sha256=hashlib.sha256(data).hexdigest(),
        arrays=tuple(arrays),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path, nargs="+")
    arguments = parser.parse_args()
    for path in arguments.snapshots:
        snapshot = parse(path)
        print(
            f"snapshot={path} stage={STAGES[snapshot.stage]} "
            f"completed_steps={snapshot.completed_steps} "
            f"sequence_length={snapshot.sequence_length} "
            f"loss_raw={snapshot.loss} bytes={SNAPSHOT_BYTES} "
            f"sha256={snapshot.sha256}"
        )
    print("TRAIN_SNAPSHOT_RESULT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
