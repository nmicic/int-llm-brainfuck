#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Strictly split the BFT1 transcript and two checkpoint byte streams."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


MAGIC = b"BFT1"
HEADER = struct.Struct("<BI")
CHECKPOINT_BYTES = 115_576
POST_PREFIX = b"saved model_trained.mgw\n"
LAST_LOSS = re.compile(rb"step 5000 / 5000 \| loss -?[0-9]+\.[0-9]{4}\n$")
COPY_CHUNK = 64 * 1024


class StreamError(ValueError):
    pass


@dataclass(frozen=True)
class SplitResult:
    transcript_bytes: int
    transcript_sha256: str
    wide_sha256: str
    f12_sha256: str
    transcript_chunks: int


@dataclass
class TemporaryOutput:
    destination: Path
    temporary: Path
    stream: BinaryIO
    digest: hashlib._Hash
    size: int = 0

    def write(self, data: bytes) -> None:
        self.stream.write(data)
        self.digest.update(data)
        self.size += len(data)


def read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise StreamError(f"truncated payload: missing {remaining} bytes")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def copy_exact(stream: BinaryIO, output: TemporaryOutput, size: int) -> None:
    remaining = size
    while remaining:
        chunk = stream.read(min(COPY_CHUNK, remaining))
        if not chunk:
            raise StreamError(f"truncated payload: missing {remaining} bytes")
        output.write(chunk)
        remaining -= len(chunk)


def make_temporary(destination: Path) -> TemporaryOutput:
    destination = destination.resolve()
    if destination.exists():
        raise StreamError(f"refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    return TemporaryOutput(
        destination=destination,
        temporary=Path(name),
        stream=os.fdopen(descriptor, "wb"),
        digest=hashlib.sha256(),
    )


def split(
    source: BinaryIO,
    transcript_path: Path,
    wide_path: Path,
    f12_path: Path,
) -> SplitResult:
    destinations = {
        transcript_path.resolve(),
        wide_path.resolve(),
        f12_path.resolve(),
    }
    if len(destinations) != 3:
        raise StreamError("output paths must be distinct")

    outputs: list[TemporaryOutput] = []
    try:
        transcript = make_temporary(transcript_path)
        outputs.append(transcript)
        wide = make_temporary(wide_path)
        outputs.append(wide)
        f12 = make_temporary(f12_path)
        outputs.append(f12)

        if read_exact(source, len(MAGIC)) != MAGIC:
            raise StreamError("invalid BFT1 magic")
        state = "pre"
        pre_chunks = 0
        post_chunks = 0
        transcript_tail = b""

        while state != "end":
            raw_header = source.read(HEADER.size)
            if not raw_header:
                raise StreamError("missing end record")
            if len(raw_header) != HEADER.size:
                raise StreamError("truncated record header")
            record_type, length = HEADER.unpack(raw_header)

            if record_type == 1:
                if length == 0:
                    raise StreamError("type-1 transcript chunk is empty")
                if state == "pre":
                    remaining = length
                    while remaining:
                        chunk = read_exact(source, min(COPY_CHUNK, remaining))
                        transcript.write(chunk)
                        transcript_tail = (transcript_tail + chunk)[-160:]
                        remaining -= len(chunk)
                    pre_chunks += 1
                elif state in ("f12", "post"):
                    prefix_size = min(length, len(POST_PREFIX))
                    prefix = read_exact(source, prefix_size)
                    if state == "f12" and (
                        length < len(POST_PREFIX) or prefix != POST_PREFIX
                    ):
                        raise StreamError(
                            "first post-checkpoint transcript chunk lacks saved marker"
                        )
                    transcript.write(prefix)
                    copy_exact(source, transcript, length - prefix_size)
                    post_chunks += 1
                    state = "post"
                else:
                    raise StreamError("transcript chunk interleaves checkpoints")
            elif record_type == 2:
                if state != "pre" or pre_chunks == 0:
                    raise StreamError("wide checkpoint is out of order or duplicated")
                if not LAST_LOSS.search(transcript_tail):
                    raise StreamError("pre-checkpoint transcript lacks final loss line")
                if length != CHECKPOINT_BYTES:
                    raise StreamError("wide checkpoint length differs")
                copy_exact(source, wide, length)
                state = "wide"
            elif record_type == 3:
                if state != "wide":
                    raise StreamError("F12 checkpoint is out of order or duplicated")
                if length != CHECKPOINT_BYTES:
                    raise StreamError("F12 checkpoint length differs")
                copy_exact(source, f12, length)
                state = "f12"
            elif record_type == 255:
                if length != 0:
                    raise StreamError("end record length is not zero")
                if state != "post" or post_chunks == 0:
                    raise StreamError("end record precedes required records")
                state = "end"
            else:
                raise StreamError(f"unknown BFT1 record type {record_type}")

        if source.read(1):
            raise StreamError("trailing bytes or records after end")
        if wide.size != CHECKPOINT_BYTES or f12.size != CHECKPOINT_BYTES:
            raise StreamError("checkpoint stream is incomplete")

        for output in outputs:
            output.stream.flush()
            os.fsync(output.stream.fileno())
            output.stream.close()
        for output in outputs:
            os.replace(output.temporary, output.destination)
        return SplitResult(
            transcript_bytes=transcript.size,
            transcript_sha256=transcript.digest.hexdigest(),
            wide_sha256=wide.digest.hexdigest(),
            f12_sha256=f12.digest.hexdigest(),
            transcript_chunks=pre_chunks + post_chunks,
        )
    except BaseException:
        for output in outputs:
            if not output.stream.closed:
                output.stream.close()
            try:
                output.temporary.unlink()
            except FileNotFoundError:
                pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--wide", type=Path, required=True)
    parser.add_argument("--f12", type=Path, required=True)
    arguments = parser.parse_args()

    if arguments.input is None:
        result = split(sys.stdin.buffer, arguments.transcript, arguments.wide, arguments.f12)
    else:
        with arguments.input.open("rb") as source:
            result = split(source, arguments.transcript, arguments.wide, arguments.f12)
    print(
        "BFT1_SPLIT=PASS "
        f"transcript_bytes={result.transcript_bytes} "
        f"transcript_sha256={result.transcript_sha256} "
        f"wide_sha256={result.wide_sha256} f12_sha256={result.f12_sha256} "
        f"transcript_chunks={result.transcript_chunks}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
