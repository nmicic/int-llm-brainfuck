#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Derive/check the RNG-mutation transcript with the pinned C model oracle."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "model/uniform-f12.mgwi"
MUTATED = ROOT / "tests/fixtures/uniform-f12-rng-mutated.mgwi"
CANONICAL_OUTPUT = ROOT / "expected_output.txt"
HARDENING_OUTPUT = ROOT / "reference/expected_rng_mutated_output.txt"


def invoke(oracle: Path, model: Path) -> bytes:
    completed = subprocess.run(
        (str(oracle), str(model)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0 or completed.stderr:
        raise SystemExit(
            f"C oracle failed for {model}: status={completed.returncode} "
            f"stderr={completed.stderr!r}"
        )
    return completed.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()

    canonical = invoke(arguments.oracle.resolve(), CANONICAL)
    if canonical != CANONICAL_OUTPUT.read_bytes():
        raise SystemExit("C transcript oracle disagrees with expected_output.txt")
    mutated = invoke(arguments.oracle.resolve(), MUTATED)
    if mutated == canonical:
        raise SystemExit("rng.state mutation did not change the sample transcript")
    if arguments.check:
        try:
            pinned = HARDENING_OUTPUT.read_bytes()
        except OSError as error:
            raise SystemExit(f"missing hardening transcript: {error}")
        if pinned != mutated:
            raise SystemExit("RNG hardening transcript drift")
    else:
        HARDENING_OUTPUT.write_bytes(mutated)
    print(
        f"bytes={len(mutated)} sha256={hashlib.sha256(mutated).hexdigest()} "
        f"path={HARDENING_OUTPUT.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
