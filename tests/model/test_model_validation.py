#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Model-load and internal Brainfuck validation gate."""

from __future__ import annotations

import argparse
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ""
PROGRAM = Path()
REFERENCE = (sys.executable, str(ROOT / "reference/bfi_ref.py"))


def run(engine: tuple[str, ...], model: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        (*engine, str(PROGRAM)),
        input=model.read_bytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=120,
    )


class ModelValidationGate(unittest.TestCase):
    @property
    def engines(self) -> tuple[tuple[str, ...], ...]:
        return (REFERENCE, (RUNNER, "--no-opt"), (RUNNER,))

    def test_source_has_exact_model_read_count(self) -> None:
        source = PROGRAM.read_bytes()
        self.assertEqual(source.count(b","), 29_944)
        self.assertFalse(set(source) - set(b"><+-.,[]\n"))

    def test_canonical_and_payload_corruption_pass_layout(self) -> None:
        for relative in (
            "model/uniform-f12.mgwi",
            "tests/fixtures/uniform-f12-corrupt.mgwi",
            "tests/fixtures/uniform-f12-rng-mutated.mgwi",
        ):
            model = ROOT / relative
            for engine in self.engines:
                with self.subTest(model=relative, engine=engine):
                    result = run(engine, model)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout, b"MODEL_OK\n")
                    self.assertEqual(result.stderr, b"")

    def test_malformed_layout_fails_inside_brainfuck(self) -> None:
        model = ROOT / "tests/fixtures/uniform-f12-malformed.mgwi"
        for engine in self.engines:
            with self.subTest(engine=engine):
                result = run(engine, model)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, b"MODEL_ERROR\n")
                self.assertEqual(result.stderr, b"")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--program", required=True, type=Path)
    arguments, unittest_args = parser.parse_known_args()
    global RUNNER, PROGRAM
    RUNNER = str(Path(arguments.runner).resolve())
    PROGRAM = arguments.program.resolve()
    program = unittest.main(argv=[sys.argv[0], *unittest_args], exit=False)
    return 0 if program.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
