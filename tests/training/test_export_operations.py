#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exact Brainfuck gate for wide and F12 MGW checkpoint serialization."""

from __future__ import annotations

import argparse
import hashlib
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from bfgen import BrainfuckBuilder  # noqa: E402
from bfops import BFOperations, LinearScratchPool  # noqa: E402
from layout import TapeAllocator  # noqa: E402
from train_export import (  # noqa: E402
    ExportWorkspace,
    MGW_BYTES,
    MGW_PREFIX_BYTES,
    TrainingExportOperations,
    mgw_prefix,
)
from trainops import PARAMETER_COUNT  # noqa: E402
from tools.mgw_precision import round_q1648  # noqa: E402


RUNNER = ""
STATS = re.compile(
    rb"BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    rb"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)\n"
)
EXPORT_BLOCK_WORDS = 2_048
EXPORT_LANES = TrainingExportOperations.ROUND_LANES


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_input(wide: bytes) -> bytes:
    parameters = wide[MGW_PREFIX_BYTES : MGW_PREFIX_BYTES + PARAMETER_COUNT * 8]
    tokenizer_offset = MGW_PREFIX_BYTES + PARAMETER_COUNT * 8
    tokenizer_words = wide[tokenizer_offset : tokenizer_offset + 26 * 8]
    seen = bytearray(256)
    for (value,) in struct.iter_unpack("<q", tokenizer_words):
        if not 1 <= value <= 255 or seen[value]:
            raise ValueError("canonical tokenizer metadata differs")
        seen[value] = 1
    rng_state = wide[tokenizer_offset + 26 * 8 :]
    if len(parameters) != PARAMETER_COUNT * 8 or len(rng_state) != 8:
        raise ValueError("canonical model payload geometry differs")
    return parameters + bytes(seen) + rng_state


def independent_f12(wide: bytes) -> bytes:
    result = bytearray(wide)
    for offset in range(
        MGW_PREFIX_BYTES,
        MGW_PREFIX_BYTES + PARAMETER_COUNT * 8,
        8,
    ):
        (value,) = struct.unpack_from("<q", result, offset)
        rounded, _ = round_q1648(value, 12)
        struct.pack_into("<q", result, offset, rounded)
    return bytes(result)


class TrainingExportOperationTests(unittest.TestCase):
    def test_schema_prefix_matches_canonical_mgw(self) -> None:
        wide = (ROOT / "model/model-wide.mgw").read_bytes()
        self.assertEqual(len(wide), MGW_BYTES)
        self.assertEqual(mgw_prefix(), wide[:MGW_PREFIX_BYTES])

    def test_bf_wide_and_f12_checkpoint_payloads(self) -> None:
        wide = (ROOT / "model/model-wide.mgw").read_bytes()
        pinned_f12 = (ROOT / "model/uniform-f12.mgw").read_bytes()
        converted = independent_f12(wide)
        self.assertEqual(converted, pinned_f12)

        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "checkpoint-export.bf"
            tape = TapeAllocator()
            output = tape.allocate("output", 1, "byte", "test")
            parameters = tape.allocate(
                "parameters",
                PARAMETER_COUNT * 8,
                "Q16.48",
                "test",
                alignment=8,
            )
            tokenizer_seen = tape.allocate(
                "tokenizer_seen", 256, "presence bytes", "test"
            )
            rng_state = tape.allocate("rng_state", 8, "u64", "test")
            fixed_scratch = tape.allocate(
                "fixed_scratch", 4_096, "typed scratch", "test"
            )
            lane_length = EXPORT_BLOCK_WORDS * 8 + 8
            controls = tape.allocate(
                "export_controls",
                lane_length,
                "traveling markers",
                "test",
                alignment=8,
            )
            scratch = tape.allocate(
                "export_scratch",
                EXPORT_LANES * lane_length,
                "traveling scratch",
                "test",
                alignment=8,
            )
            tape.validate()

            builder = BrainfuckBuilder(streaming=True)
            try:
                for region in (parameters, tokenizer_seen, rng_state):
                    for cell in range(region.start, region.end):
                        builder.move_to(cell)
                        builder.emit(",")
                operations = BFOperations(
                    builder,
                    LinearScratchPool(
                        fixed_scratch.start, fixed_scratch.length
                    ),
                )
                exporter = TrainingExportOperations(builder, operations)
                parameter_words = [
                    list(range(cell, cell + 8))
                    for cell in range(parameters.start, parameters.end, 8)
                ]
                rng_word = list(range(rng_state.start, rng_state.end))
                workspace = ExportWorkspace(
                    controls,
                    scratch,
                    EXPORT_BLOCK_WORDS,
                    EXPORT_LANES,
                )
                exporter.emit_payload(
                    parameter_words,
                    tokenizer_seen,
                    rng_word,
                    output.start,
                    f12=False,
                )
                exporter.emit_payload(
                    parameter_words,
                    tokenizer_seen,
                    rng_word,
                    output.start,
                    f12=True,
                    workspace=workspace,
                )
                # Re-emit the wide image after quantization to prove that the
                # export path rounded only its traveling copy.
                exporter.emit_payload(
                    parameter_words,
                    tokenizer_seen,
                    rng_word,
                    output.start,
                    f12=False,
                )
                builder.write(program)
            finally:
                builder.close()

            completed = subprocess.run(
                (RUNNER, "--stats", str(program)),
                input=model_input(wide),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=7_200,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIsNotNone(STATS.fullmatch(completed.stderr))
            self.assertEqual(completed.stdout[:MGW_BYTES], wide)
            self.assertEqual(
                completed.stdout[MGW_BYTES : 2 * MGW_BYTES], converted
            )
            self.assertEqual(completed.stdout[2 * MGW_BYTES :], wide)
            self.assertEqual(len(completed.stdout), 3 * MGW_BYTES)
            print(
                f"TRAIN_EXPORT_OP program_bytes={program.stat().st_size} "
                f"output_bytes={len(completed.stdout)} "
                f"wide_sha256={sha256(completed.stdout[:MGW_BYTES])} "
                f"f12_sha256="
                f"{sha256(completed.stdout[MGW_BYTES:2 * MGW_BYTES])} "
                f"wide_after_sha256="
                f"{sha256(completed.stdout[2 * MGW_BYTES:])} "
                f"{completed.stderr.decode('ascii').strip()}"
            )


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
