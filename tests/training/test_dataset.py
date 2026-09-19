#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Small exact gates for the Brainfuck Phase 2 dataset decoder."""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gen_train import generate_dataset_diagnostic  # noqa: E402


RUNNER = ""


def normalize(payload: bytes) -> list[bytes]:
    documents: list[bytes] = []
    for line in payload.split(b"\n"):
        trimmed = line.rstrip(b"\r")
        if trimmed:
            documents.append(trimmed)
    return documents


class TrainingDatasetBrainfuck(unittest.TestCase):
    def assert_dataset(self, payload: bytes) -> None:
        documents = normalize(payload)
        expected = (
            b"BFD2"
            + struct.pack("<I", len(documents))
            + b"\0".join(documents)
            + b"\0"
        )
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "dataset.bf"
            map_path = Path(directory) / "dataset.map"
            generate_dataset_diagnostic(
                program,
                map_path,
                len(payload),
                len(documents),
            )
            completed = subprocess.run(
                (RUNNER, str(program)),
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stderr, b"")
            self.assertEqual(completed.stdout, expected)
            self.assertIn(
                "Phase 2 dataset diagnostic tape map",
                map_path.read_text("utf-8"),
            )

    def test_lf_and_final_unterminated_document(self) -> None:
        self.assert_dataset(b"ada\nkayla")

    def test_empty_lines_and_repeated_cr_trimming(self) -> None:
        self.assert_dataset(
            b"\n\r\nada\r\r\n\rgrace\r\nx\r\ry\nz\r\r"
        )

    def test_internal_cr_is_retained(self) -> None:
        self.assert_dataset(b"a\rb\ncc\r\rdd\n")

    def test_wrong_internal_document_assertion_rejects(self) -> None:
        payload = b"ada\nkayla"
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "dataset.bf"
            generate_dataset_diagnostic(
                program,
                None,
                len(payload),
                3,
            )
            completed = subprocess.run(
                (RUNNER, str(program)),
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stdout, b"DATASET_ERROR\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    arguments, unittest_arguments = parser.parse_known_args()
    global RUNNER
    RUNNER = str(Path(arguments.runner).resolve())
    program = unittest.main(
        argv=[sys.argv[0], *unittest_arguments], exit=False
    )
    return 0 if program.result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
