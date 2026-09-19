#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exact small gates for Brainfuck tokenizer construction."""

from __future__ import annotations

import argparse
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gen_train import generate_tokenizer_diagnostic  # noqa: E402


RUNNER = ""
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)


def normalized_documents(payload: bytes) -> list[bytes]:
    documents = []
    for line in payload.split(b"\n"):
        retained = line.rstrip(b"\r")
        if retained:
            documents.append(retained)
    return documents


def expected_tokenizer(payload: bytes) -> bytes:
    vocabulary = sorted(set(b"".join(normalized_documents(payload))))
    count = len(vocabulary)
    return (
        b"BFTK"
        + struct.pack("<H", count)
        + struct.pack("<H", count)
        + bytes(vocabulary)
    )


class TrainingTokenizerBrainfuck(unittest.TestCase):
    def assert_tokenizer(self, payload: bytes) -> None:
        documents = normalized_documents(payload)
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "tokenizer.bf"
            generate_tokenizer_diagnostic(
                program,
                None,
                len(payload),
                len(documents),
            )
            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIsNotNone(STATS.fullmatch(completed.stderr))
            self.assertEqual(completed.stdout, expected_tokenizer(payload))

    def test_sorted_subset_and_bos(self) -> None:
        self.assert_tokenizer(b"cab\nbad")

    def test_trailing_cr_is_not_a_token(self) -> None:
        self.assert_tokenizer(b"a\r\r\n\r\nb\r")

    def test_internal_cr_is_a_token(self) -> None:
        self.assert_tokenizer(b"b\rc\r\rx\nq\r\r")

    def test_all_canonical_token_bytes_are_derived(self) -> None:
        self.assert_tokenizer(b"zyxwvutsrqponmlkjihgfedcba")

    def test_wrong_document_count_rejects_before_tokenizer(self) -> None:
        payload = b"ada\nkayla"
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "tokenizer-invalid.bf"
            generate_tokenizer_diagnostic(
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
