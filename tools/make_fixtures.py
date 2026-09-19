#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Create deterministic non-computational Phase 1 model fixtures."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "model/uniform-f12.mgwi"
MALFORMED = ROOT / "tests/fixtures/uniform-f12-malformed.mgwi"
RNG_MUTATED = ROOT / "tests/fixtures/uniform-f12-rng-mutated.mgwi"
SOURCE_SHA256 = "6f2e5e2e97840e65a4c9edc0a70f48cede5e02f15bd2a0dbe8285b5d9bf81e51"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def malformed_bytes() -> bytes:
    raw = bytearray(SOURCE.read_bytes())
    if len(raw) != 29_944 or digest(raw) != SOURCE_SHA256:
        raise ValueError("canonical MGWI source pin mismatch")
    # Config.hidden_dim begins at byte 64.  Change 32 to 31 while retaining
    # the exact file length and every payload byte.
    if raw[64:68] != (32).to_bytes(4, "little", signed=True):
        raise ValueError("unexpected hidden_dim encoding")
    raw[64:68] = (31).to_bytes(4, "little", signed=True)
    return bytes(raw)


def rng_mutated_bytes() -> bytes:
    raw = bytearray(SOURCE.read_bytes())
    if len(raw) != 29_944 or digest(raw) != SOURCE_SHA256:
        raise ValueError("canonical MGWI source pin mismatch")
    # Change only the least-significant bit of the raw uint64 rng.state
    # payload.  Header, layout, tokenizer, and every model weight stay exact.
    if raw[29_936:29_944] != bytes.fromhex("4cbfd20a868e29db"):
        raise ValueError("unexpected canonical rng.state encoding")
    raw[29_936] ^= 1
    return bytes(raw)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    fixtures = (
        (MALFORMED, malformed_bytes()),
        (RNG_MUTATED, rng_mutated_bytes()),
    )
    if arguments.check:
        for path, expected in fixtures:
            try:
                actual = path.read_bytes()
            except OSError as error:
                raise SystemExit(f"missing fixture {path}: {error}")
            if actual != expected:
                raise SystemExit(f"fixture drift: {path}")
    else:
        for path, expected in fixtures:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(expected)
    for path, expected in fixtures:
        print(f"sha256={digest(expected)}  {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
