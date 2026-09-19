#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Check the ordinary C training transcript and wide checkpoint pins."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


TRANSCRIPT_BYTES = 155_509
TRANSCRIPT_SHA256 = "f08ab58cf3c44bfca056b3504733c5993ce2b491c295b0d055feb202d4116823"
CHECKPOINT_BYTES = 115_576
CHECKPOINT_SHA256 = "466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_pin(path: Path, size: int, digest: str) -> None:
    if not path.is_file():
        raise ValueError(f"missing file: {path}")
    if path.stat().st_size != size:
        raise ValueError(f"{path}: size differs from pin")
    actual = sha256(path)
    if actual != digest:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {digest}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual-transcript", type=Path, required=True)
    parser.add_argument("--expected-transcript", type=Path, required=True)
    parser.add_argument("--actual-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint", type=Path, required=True)
    arguments = parser.parse_args()

    require_pin(
        arguments.expected_transcript,
        TRANSCRIPT_BYTES,
        TRANSCRIPT_SHA256,
    )
    require_pin(
        arguments.actual_transcript,
        TRANSCRIPT_BYTES,
        TRANSCRIPT_SHA256,
    )
    require_pin(
        arguments.expected_checkpoint,
        CHECKPOINT_BYTES,
        CHECKPOINT_SHA256,
    )
    require_pin(
        arguments.actual_checkpoint,
        CHECKPOINT_BYTES,
        CHECKPOINT_SHA256,
    )
    print(
        "PHASE2_ORACLE_BASELINE=PASS "
        f"transcript_bytes={TRANSCRIPT_BYTES} "
        f"transcript_sha256={TRANSCRIPT_SHA256} "
        f"checkpoint_bytes={CHECKPOINT_BYTES} "
        f"checkpoint_sha256={CHECKPOINT_SHA256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
