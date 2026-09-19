#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Extract the first pinned runtime sample line for the one-name BF gate."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / "expected_output.txt"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()

    lines = EXPECTED.read_bytes().splitlines(keepends=True)
    matches = [line for line in lines if line.startswith(b"SAMPLE 01 ")]
    if len(matches) != 1 or not matches[0].endswith(b"\n"):
        raise SystemExit("expected_output.txt has no unique LF-terminated SAMPLE 01 line")
    payload = matches[0]
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_bytes(payload)
    print(f"bytes={len(payload)} sha256={hashlib.sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
