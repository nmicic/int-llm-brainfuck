#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Derive/check the zero-RNG eight-position boundary fixture."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model/uniform-f12.mgwi"
EXPECTED = ROOT / "reference/expected_boundary0.bin"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    completed = subprocess.run(
        (str(arguments.oracle.resolve()), str(MODEL)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0 or completed.stderr:
        raise SystemExit(
            f"boundary oracle failed: status={completed.returncode} "
            f"stderr={completed.stderr!r}"
        )
    if len(completed.stdout) != 33 or not completed.stdout.startswith(b"BFBD"):
        raise SystemExit("boundary oracle emitted an invalid record")
    if arguments.check:
        try:
            expected = EXPECTED.read_bytes()
        except OSError as error:
            raise SystemExit(f"missing boundary fixture: {error}")
        if expected != completed.stdout:
            raise SystemExit("boundary fixture drift")
    else:
        EXPECTED.write_bytes(completed.stdout)
    print(
        f"bytes={len(completed.stdout)} "
        f"sha256={hashlib.sha256(completed.stdout).hexdigest()} "
        f"path={EXPECTED.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
