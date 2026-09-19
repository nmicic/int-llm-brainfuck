#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Regenerate or check the four pinned Phase 2 oracle snapshots."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

from train_snapshot import parse


FILENAMES = (
    "first-forward.bfs",
    "first-gradients.bfs",
    "post-step-0001.bfs",
    "post-step-0020.bfs",
)
EXPECTED_BOUNDARIES = ((1, 0), (2, 0), (3, 1), (3, 20))


def run_oracle(oracle: Path, dataset: Path, stop_after: int, output: Path) -> None:
    result = subprocess.run(
        (
            str(oracle),
            "--input",
            str(dataset),
            "--stop-after",
            str(stop_after),
            "--output-dir",
            str(output),
        ),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"training oracle N={stop_after} exited {result.returncode}: "
            f"{result.stderr}"
        )
    expected = (
        "num params: 14272\nTRAIN_DUMP_RESULT=PASS "
        f"stop_after={stop_after} schedule_denominator=5000\n"
    )
    if result.stdout != expected:
        raise RuntimeError(
            f"training oracle N={stop_after} marker differs: {result.stdout!r}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()

    oracle = arguments.oracle.resolve()
    dataset = arguments.input.resolve()
    output_directory = arguments.output_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="brainfuck-train-fixtures-") as name:
        generated = Path(name)
        generated_one = generated / "n1"
        generated_twenty = generated / "n20"
        generated_one.mkdir()
        generated_twenty.mkdir()
        run_oracle(oracle, dataset, 1, generated_one)
        run_oracle(oracle, dataset, 20, generated_twenty)

        for filename in FILENAMES[:3]:
            if (generated_one / filename).read_bytes() != (
                generated_twenty / filename
            ).read_bytes():
                raise RuntimeError(f"N=1 and N=20 differ at {filename}")

        output_directory.mkdir(parents=True, exist_ok=True)
        for filename, boundary in zip(
            FILENAMES, EXPECTED_BOUNDARIES, strict=True
        ):
            source_directory = (
                generated_one if filename != "post-step-0020.bfs" else generated_twenty
            )
            source = source_directory / filename
            snapshot = parse(source)
            if (snapshot.stage, snapshot.completed_steps) != boundary:
                raise RuntimeError(f"{filename}: boundary differs")
            destination = output_directory / filename
            if arguments.check:
                if (
                    not destination.is_file()
                    or destination.read_bytes() != source.read_bytes()
                ):
                    raise RuntimeError(f"fixture differs: {destination}")
            else:
                destination.write_bytes(source.read_bytes())
            print(
                f"bytes={source.stat().st_size} sha256={snapshot.sha256} "
                f"path={destination}"
            )
    print("TRAIN_FIXTURES=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
