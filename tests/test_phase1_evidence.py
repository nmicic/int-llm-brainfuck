#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tools/check_phase1_evidence.py"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Phase1EvidenceTests(unittest.TestCase):
    def make_fixture(self, root: Path) -> tuple[Path, Path, Path, Path]:
        run_id = "fixture-run"
        files = {
            "microgpt.bf": b"+.\n",
            "expected_output.txt": b"canonical\n",
            "build/actual_output.txt": b"canonical\n",
            "reference/expected_corrupt_output.txt": b"corrupt\n",
            "build/actual_corrupt_output.txt": b"corrupt\n",
            "reference/expected_rng_mutated_output.txt": b"rng\n",
            "build/actual_rng_mutated_output.txt": b"rng\n",
            "reference/expected_model_error.txt": b"MODEL_ERROR\n",
            "build/actual_model_error.txt": b"MODEL_ERROR\n",
            "build/malformed.stats": (
                b"BF_STATS elapsed_seconds=0.1 executed_opcodes=10 max_cell=20\n"
            ),
        }
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        log = root / "run.log"
        log.write_text(
            "PRIMITIVE_VECTORS=PASS\n"
            "PHASE1_DIAGNOSTICS=PASS\n"
            "BF_GENERATED=PASS\n"
            "BF_VERIFY=PASS\n",
            encoding="utf-8",
        )
        evidence = root / "run.evidence"
        evidence_lines = [
            f"run_id={run_id}",
            "host=www.dns9.app",
            "command=/usr/bin/time -v make verify",
            "completed_utc=2026-01-01T00:10:00+00:00",
            "wall_seconds=100",
            "make_verify_exit=0",
        ]
        for name in (
            "microgpt.bf",
            "expected_output.txt",
            "reference/expected_corrupt_output.txt",
            "reference/expected_rng_mutated_output.txt",
            "build/actual_output.txt",
            "build/actual_corrupt_output.txt",
            "build/actual_rng_mutated_output.txt",
        ):
            data = files[name]
            evidence_lines.append(f"{digest(data)}  {name}")
        for name in (
            "expected_output.txt",
            "reference/expected_corrupt_output.txt",
            "reference/expected_rng_mutated_output.txt",
            "build/actual_output.txt",
            "build/actual_corrupt_output.txt",
            "build/actual_rng_mutated_output.txt",
        ):
            evidence_lines.append(f"{len(files[name])} {name}")
        evidence_lines.extend(
            [
                "BF_STATS elapsed_seconds=1.0 executed_opcodes=100 max_cell=30",
                "BF_STATS elapsed_seconds=1.1 executed_opcodes=101 max_cell=31",
                "BF_STATS elapsed_seconds=1.2 executed_opcodes=102 max_cell=32",
                "BF_VERIFY=PASS",
            ]
        )
        evidence.write_text("\n".join(evidence_lines) + "\n", encoding="utf-8")

        cpu_log = root / "run.cpu.log"
        cpu_log.write_text(
            "2026-01-01T00:00:00+00:00\n"
            "101 10 00:00:10 99.9 R+ build/bfi --stats microgpt.bf\n"
            "102 10 00:00:10 99.9 R+ build/bfi --stats microgpt.bf\n"
            "103 10 00:00:10 99.9 R+ build/bfi --stats microgpt.bf\n"
            "2026-01-01T00:05:00+00:00\n"
            "101 310 00:05:10 99.9 R+ build/bfi --stats microgpt.bf\n"
            "102 310 00:05:10 99.9 R+ build/bfi --stats microgpt.bf\n"
            "103 310 00:05:10 99.9 R+ build/bfi --stats microgpt.bf\n",
            encoding="utf-8",
        )
        status = root / "run.status"
        status.write_text(
            f"PHASE1_VERIFY=PASS run_id={run_id} exit=0 wall_seconds=100 "
            f"completed_utc=2026-01-01T00:10:00+00:00 log={log} "
            f"evidence={evidence}\n",
            encoding="utf-8",
        )
        return status, log, evidence, cpu_log

    def invoke(
        self, root: Path, paths: tuple[Path, Path, Path, Path]
    ) -> subprocess.CompletedProcess[str]:
        status, log, evidence, cpu_log = paths
        return subprocess.run(
            (
                sys.executable,
                str(CHECKER),
                "--repo",
                str(root),
                "--status",
                str(status),
                "--log",
                str(log),
                "--evidence",
                str(evidence),
                "--cpu-log",
                str(cpu_log),
            ),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    def test_accepts_complete_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.invoke(root, self.make_fixture(root))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("PHASE1_EVIDENCE=PASS", result.stdout)

    def test_rejects_changed_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            (root / "build/actual_output.txt").write_bytes(b"changed\n")
            result = self.invoke(root, paths)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("PHASE1_EVIDENCE=FAIL", result.stderr)


if __name__ == "__main__":
    unittest.main()
