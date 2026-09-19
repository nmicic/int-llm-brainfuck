#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Fetch or copy the pinned training corpus, then verify its exact bytes."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "988aa59e4d8fefa526d06f3b453ad116258398d4"
SOURCE_URL = (
    "https://raw.githubusercontent.com/karpathy/makemore/"
    f"{SOURCE_COMMIT}/names.txt"
)
EXPECTED_SIZE = 228_145
EXPECTED_SHA256 = "0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d"
EXPECTED_LF = 32_032
EXPECTED_DOCUMENTS = 32_033
EXPECTED_MIN_DOCUMENT = 2
EXPECTED_MAX_DOCUMENT = 15
EXPECTED_ALPHABET = b"abcdefghijklmnopqrstuvwxyz"


@dataclass(frozen=True)
class DatasetSummary:
    size: int
    sha256: str
    line_feeds: int
    documents: int
    minimum_document_bytes: int
    maximum_document_bytes: int
    alphabet: bytes


def inspect(data: bytes) -> DatasetSummary:
    if not data:
        raise ValueError("dataset is empty")
    if data.endswith((b"\n", b"\r")):
        raise ValueError("final document must not be LF/CR-terminated")
    if b"\r" in data:
        raise ValueError("dataset contains CR bytes")
    documents = data.split(b"\n")
    if any(not document for document in documents):
        raise ValueError("dataset contains an empty document")
    alphabet = bytes(sorted(set(data) - {0x0A}))
    if any(byte < ord("a") or byte > ord("z") for byte in alphabet):
        raise ValueError("dataset contains a non-lowercase-ASCII name byte")
    lengths = [len(document) for document in documents]
    return DatasetSummary(
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        line_feeds=data.count(b"\n"),
        documents=len(documents),
        minimum_document_bytes=min(lengths),
        maximum_document_bytes=max(lengths),
        alphabet=alphabet,
    )


def verify(data: bytes) -> DatasetSummary:
    summary = inspect(data)
    expected = {
        "size": EXPECTED_SIZE,
        "sha256": EXPECTED_SHA256,
        "line_feeds": EXPECTED_LF,
        "documents": EXPECTED_DOCUMENTS,
        "minimum_document_bytes": EXPECTED_MIN_DOCUMENT,
        "maximum_document_bytes": EXPECTED_MAX_DOCUMENT,
        "alphabet": EXPECTED_ALPHABET,
    }
    for field, value in expected.items():
        actual = getattr(summary, field)
        if actual != value:
            raise ValueError(f"{field} is {actual!r}, expected {value!r}")
    return summary


def atomic_write(destination: Path, data: bytes) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "input.txt")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    arguments = parser.parse_args()
    output = arguments.output.resolve()

    if output.exists():
        summary = verify(output.read_bytes())
        origin = "existing"
    elif arguments.verify_only:
        raise FileNotFoundError(f"missing pinned dataset: {output}")
    else:
        if arguments.source is not None:
            data = arguments.source.resolve().read_bytes()
            origin = "local-source"
        else:
            request = urllib.request.Request(
                SOURCE_URL,
                headers={"User-Agent": "int-llm-brainfuck-dataset-fetch/1"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read(EXPECTED_SIZE + 1)
            origin = "pinned-upstream"
        summary = verify(data)
        atomic_write(output, data)

    print(
        "DATASET_RESULT=PASS "
        f"origin={origin} bytes={summary.size} documents={summary.documents} "
        f"lf={summary.line_feeds} sha256={summary.sha256} path={output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
