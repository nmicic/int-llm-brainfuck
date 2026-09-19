#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Strictly validate the preserved outcome of one full Phase 1 run."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path


STATUS = re.compile(
    r"^PHASE1_VERIFY=(PASS|FAIL) run_id=(\S+) exit=(\d+) "
    r"wall_seconds=(\d+) completed_utc=(\S+) log=(\S+) evidence=(\S+)$"
)
SHA256_LINE = re.compile(r"^([0-9a-f]{64})\s+(.+)$")
SIZE_LINE = re.compile(r"^\s*(\d+)\s+(.+)$")
STATS_LINE = re.compile(
    r"^BF_STATS elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
    r"executed_opcodes=([1-9][0-9]*) max_cell=([0-9]+)$"
)
CPU_LINE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+([0-9:-]+)\s+([0-9.]+)\s+\S+\s+"
    r"build/bfi --stats microgpt\.bf$"
)
TAPE_CELLS = 4_194_304

OUTPUT_PAIRS = (
    ("expected_output.txt", "build/actual_output.txt"),
    (
        "reference/expected_corrupt_output.txt",
        "build/actual_corrupt_output.txt",
    ),
    (
        "reference/expected_rng_mutated_output.txt",
        "build/actual_rng_mutated_output.txt",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_key_values(lines: list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in lines:
        match = re.fullmatch(r"([a-z][a-z0-9_]*)=(.*)", line)
        if match is None:
            continue
        key, value = match.groups()
        values[key] = value
    return values


def cpu_seconds(value: str) -> int:
    days = 0
    clock = value
    if "-" in value:
        day_text, clock = value.split("-", 1)
        days = int(day_text)
    fields = [int(part) for part in clock.split(":")]
    if len(fields) == 2:
        hours = 0
        minutes, seconds = fields
    elif len(fields) == 3:
        hours, minutes, seconds = fields
    else:
        raise ValueError(f"invalid CPU time: {value}")
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def require_file(path: Path, errors: list[str]) -> bool:
    if not path.is_file():
        errors.append(f"missing file: {path}")
        return False
    return True


def validate(arguments: argparse.Namespace) -> tuple[list[str], str]:
    errors: list[str] = []
    repo = arguments.repo.resolve()
    status_path = arguments.status.resolve()
    log_path = arguments.log.resolve()
    evidence_path = arguments.evidence.resolve()
    cpu_path = arguments.cpu_log.resolve()
    for path in (status_path, log_path, evidence_path, cpu_path):
        require_file(path, errors)
    if errors:
        return errors, "unknown"

    status_text = status_path.read_text(encoding="utf-8").strip()
    status_match = STATUS.fullmatch(status_text)
    if status_match is None:
        errors.append("status does not match the completed wrapper format")
        run_id = "unknown"
    else:
        (
            outcome,
            run_id,
            exit_code,
            wall_seconds,
            completed_utc,
            status_log,
            status_evidence,
        ) = status_match.groups()
        if outcome != "PASS" or exit_code != "0":
            errors.append(f"wrapper outcome is {outcome} with exit {exit_code}")
        if int(wall_seconds) <= 0:
            errors.append("wrapper wall time is not positive")
        if Path(status_log).resolve() != log_path:
            errors.append("status log path does not match the supplied log")
        if Path(status_evidence).resolve() != evidence_path:
            errors.append("status evidence path does not match the supplied evidence")

    log_lines = log_path.read_text(encoding="utf-8", errors="strict").splitlines()
    for marker in (
        "PHASE1_DIAGNOSTICS=PASS",
        "BF_GENERATED=PASS",
        "PRIMITIVE_VECTORS=PASS",
    ):
        if marker not in log_lines:
            errors.append(f"missing Make marker: {marker}")
    if log_lines.count("BF_VERIFY=PASS") != 1:
        errors.append("the Make log must contain exactly one literal BF_VERIFY=PASS")
    if any(line == "BF_VERIFY=FAIL" for line in log_lines):
        errors.append("the Make log contains BF_VERIFY=FAIL")

    evidence_lines = evidence_path.read_text(encoding="utf-8").splitlines()
    evidence_values = parse_key_values(evidence_lines)
    if evidence_values.get("run_id") != run_id:
        errors.append("status and evidence run IDs differ")
    if evidence_values.get("host") != "www.dns9.app":
        errors.append("unexpected evidence host")
    if evidence_values.get("command") != "/usr/bin/time -v make verify":
        errors.append("unexpected verification command")
    if evidence_values.get("make_verify_exit") != "0":
        errors.append("evidence make_verify_exit is not zero")
    if status_match is not None:
        if evidence_values.get("wall_seconds") != wall_seconds:
            errors.append("status and evidence wall times differ")
        if evidence_values.get("completed_utc") != completed_utc:
            errors.append("status and evidence completion timestamps differ")
    if evidence_lines.count("BF_VERIFY=PASS") != 1:
        errors.append("evidence must contain exactly one literal BF_VERIFY=PASS")

    hashes: dict[str, str] = {}
    sizes: dict[str, int] = {}
    stats: list[tuple[float, int, int]] = []
    for line in evidence_lines:
        hash_match = SHA256_LINE.fullmatch(line)
        if hash_match is not None:
            digest, name = hash_match.groups()
            hashes[name.lstrip("*")] = digest
            continue
        size_match = SIZE_LINE.fullmatch(line)
        if size_match is not None and size_match.group(2) != "total":
            size, name = size_match.groups()
            sizes[name] = int(size)
            continue
        stats_match = STATS_LINE.fullmatch(line)
        if stats_match is not None:
            elapsed, opcodes, max_cell = stats_match.groups()
            stats.append((float(elapsed), int(opcodes), int(max_cell)))

    required_paths = ["microgpt.bf"]
    for expected, actual in OUTPUT_PAIRS:
        required_paths.extend((expected, actual))
        if hashes.get(expected) != hashes.get(actual):
            errors.append(f"evidence hash mismatch: {expected} != {actual}")
        if sizes.get(expected) != sizes.get(actual):
            errors.append(f"evidence size mismatch: {expected} != {actual}")
    for name in required_paths:
        path = repo / name
        if not require_file(path, errors):
            continue
        recorded = hashes.get(name)
        if recorded is None:
            errors.append(f"missing evidence SHA-256: {name}")
        elif sha256(path) != recorded:
            errors.append(f"current file differs from evidence: {name}")
        if name != "microgpt.bf" and sizes.get(name) != path.stat().st_size:
            errors.append(f"current file size differs from evidence: {name}")

    malformed_expected = repo / "reference/expected_model_error.txt"
    malformed_actual = repo / "build/actual_model_error.txt"
    malformed_stats = repo / "build/malformed.stats"
    if require_file(malformed_expected, errors) and require_file(malformed_actual, errors):
        if sha256(malformed_expected) != sha256(malformed_actual):
            errors.append("malformed-model output differs from its fixture")
    if require_file(malformed_stats, errors):
        malformed_line = malformed_stats.read_text(encoding="utf-8").strip()
        if STATS_LINE.fullmatch(malformed_line) is None:
            errors.append("malformed-model runner stats are invalid")

    if len(stats) != 3:
        errors.append(f"expected three full-lane stats lines, found {len(stats)}")
    for elapsed, opcodes, max_cell in stats:
        if elapsed <= 0 or opcodes <= 0:
            errors.append("full-lane elapsed time/opcode count is not positive")
        if max_cell >= TAPE_CELLS:
            errors.append(f"full lane exceeded the BF8 tape: max_cell={max_cell}")

    histories: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for line in cpu_path.read_text(encoding="utf-8").splitlines():
        match = CPU_LINE.fullmatch(line)
        if match is None:
            continue
        pid, elapsed, cpu, _ = match.groups()
        histories[int(pid)].append((int(elapsed), cpu_seconds(cpu)))
    if len(histories) != 3:
        errors.append(f"expected three full-lane CPU histories, found {len(histories)}")
    for pid, samples in histories.items():
        if len(samples) < 2:
            errors.append(f"PID {pid} has fewer than two CPU samples")
            continue
        if any(later[0] <= earlier[0] or later[1] <= earlier[1]
               for earlier, later in zip(samples, samples[1:])):
            errors.append(f"PID {pid} CPU history is not strictly increasing")

    return errors, run_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--cpu-log", type=Path, required=True)
    arguments = parser.parse_args()
    errors, run_id = validate(arguments)
    if errors:
        for error in errors:
            print(f"evidence error: {error}", file=sys.stderr)
        print(f"PHASE1_EVIDENCE=FAIL run_id={run_id}", file=sys.stderr)
        return 1
    print(
        f"PHASE1_EVIDENCE=PASS run_id={run_id} "
        f"log_sha256={sha256(arguments.log)} "
        f"evidence_sha256={sha256(arguments.evidence)} "
        f"cpu_log_sha256={sha256(arguments.cpu_log)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
