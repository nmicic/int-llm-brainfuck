#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić

from __future__ import annotations

import io
import struct
import tempfile
import unittest
from pathlib import Path

from tools import split_training_stream


PRE = b"banner\nstep 5000 / 5000 | loss 1.2345\n"
POST = b"saved model_trained.mgw\n\n--- inference ---\nsample  1: kayla\n"
WIDE = bytes((index * 3) & 0xFF for index in range(115_576))
F12 = bytes((index * 7) & 0xFF for index in range(115_576))


def record(record_type: int, payload: bytes = b"") -> bytes:
    return struct.pack("<BI", record_type, len(payload)) + payload


def valid_stream() -> bytes:
    return (
        b"BFT1"
        + record(1, PRE[:7])
        + record(1, PRE[7:])
        + record(2, WIDE)
        + record(3, F12)
        + record(1, POST)
        + record(255)
    )


class TrainingStreamSplitterTests(unittest.TestCase):
    def invoke(self, data: bytes):
        temporary = tempfile.TemporaryDirectory()
        directory = Path(temporary.name)
        paths = (
            directory / "transcript.txt",
            directory / "wide.mgw",
            directory / "f12.mgw",
        )
        try:
            result = split_training_stream.split(io.BytesIO(data), *paths)
        except BaseException:
            temporary.cleanup()
            raise
        return temporary, paths, result

    def assert_rejected(self, data: bytes, pattern: str) -> None:
        with self.assertRaisesRegex(split_training_stream.StreamError, pattern):
            self.invoke(data)

    def test_splits_valid_repeated_transcript_chunks(self) -> None:
        temporary, paths, result = self.invoke(valid_stream())
        with temporary:
            transcript, wide, f12 = paths
            self.assertEqual(transcript.read_bytes(), PRE + POST)
            self.assertEqual(wide.read_bytes(), WIDE)
            self.assertEqual(f12.read_bytes(), F12)
            self.assertEqual(result.transcript_chunks, 3)

    def test_rejects_magic_empty_chunk_and_missing_final_loss(self) -> None:
        self.assert_rejected(b"NOPE", "magic")
        self.assert_rejected(b"BFT1" + record(1) + record(255), "empty")
        data = (
            b"BFT1"
            + record(1, b"step 4999 / 5000 | loss 1.0\n")
            + record(2, WIDE)
        )
        self.assert_rejected(data, "final loss")

    def test_rejects_checkpoint_lengths_and_interleaving(self) -> None:
        self.assert_rejected(
            b"BFT1" + record(1, PRE) + record(2, WIDE[:-1]),
            "wide checkpoint length",
        )
        data = b"BFT1" + record(1, PRE) + record(2, WIDE) + record(1, POST)
        self.assert_rejected(data, "interleave")
        data = b"BFT1" + record(1, PRE) + record(3, F12)
        self.assert_rejected(data, "F12 checkpoint")

    def test_rejects_missing_saved_marker_and_bad_end(self) -> None:
        prefix = b"BFT1" + record(1, PRE) + record(2, WIDE) + record(3, F12)
        self.assert_rejected(prefix + record(1, b"wrong\n"), "saved marker")
        self.assert_rejected(prefix + record(255), "precedes")
        self.assert_rejected(prefix + record(1, POST) + record(255, b"x"), "not zero")

    def test_rejects_unknown_truncation_and_trailing_data(self) -> None:
        self.assert_rejected(b"BFT1" + record(99), "unknown")
        self.assert_rejected(b"BFT1\x01", "truncated record header")
        self.assert_rejected(valid_stream()[:-3], "truncated record header")
        self.assert_rejected(valid_stream() + b"x", "trailing")
        self.assert_rejected(valid_stream() + record(1, b"later"), "trailing")

    def test_refuses_existing_or_aliased_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            existing = directory / "existing"
            existing.write_bytes(b"keep")
            with self.assertRaisesRegex(split_training_stream.StreamError, "overwrite"):
                split_training_stream.split(
                    io.BytesIO(valid_stream()),
                    existing,
                    directory / "wide",
                    directory / "f12",
                )
            with self.assertRaisesRegex(split_training_stream.StreamError, "distinct"):
                split_training_stream.split(
                    io.BytesIO(valid_stream()),
                    directory / "same",
                    directory / "same",
                    directory / "f12-other",
                )

    def test_failure_does_not_publish_partial_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            paths = (
                directory / "transcript.txt",
                directory / "wide.mgw",
                directory / "f12.mgw",
            )
            with self.assertRaisesRegex(
                split_training_stream.StreamError, "saved marker"
            ):
                split_training_stream.split(
                    io.BytesIO(
                        b"BFT1"
                        + record(1, PRE)
                        + record(2, WIDE)
                        + record(3, F12)
                        + record(1, b"wrong\n")
                    ),
                    *paths,
                )
            self.assertFalse(any(path.exists() for path in paths))


if __name__ == "__main__":
    unittest.main()
