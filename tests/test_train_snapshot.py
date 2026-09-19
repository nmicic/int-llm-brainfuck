#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools import train_snapshot


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIRECTORY = ROOT / "reference/training"
PINS = {
    "first-forward.bfs": (
        1,
        0,
        917_212_313_132_735,
        "16b3dcffd41af4896bfdb7676c1214abd412dff0784fb6e59be9d20206776ed4",
    ),
    "first-gradients.bfs": (
        2,
        0,
        917_212_313_132_735,
        "64cfdde80970ebf3682520847c2df741124f55d8c15db1e6de54738dbb1fe409",
    ),
    "post-step-0001.bfs": (
        3,
        1,
        917_212_313_132_735,
        "ad94f09db41fd73e5b073f588decc1bfd60e1c2d405e6f632708db827f41471f",
    ),
    "post-step-0020.bfs": (
        3,
        20,
        643_470_880_369_209,
        "e6e3d64c845473b06ba34942456c2c689f895e5ca269e2486583930706431ced",
    ),
}


class TrainingSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshots = {
            name: train_snapshot.parse(FIXTURE_DIRECTORY / name)
            for name in PINS
        }

    def test_fixture_headers_and_hashes_are_pinned(self) -> None:
        for name, (stage, steps, loss, digest) in PINS.items():
            with self.subTest(name=name):
                snapshot = self.snapshots[name]
                self.assertEqual(snapshot.stage, stage)
                self.assertEqual(snapshot.completed_steps, steps)
                self.assertEqual(snapshot.loss, loss)
                self.assertEqual(snapshot.sha256, digest)
                self.assertEqual(snapshot.sequence_length, 7)

    def test_state_transitions_cover_backward_and_adam(self) -> None:
        forward = self.snapshots["first-forward.bfs"]
        gradients = self.snapshots["first-gradients.bfs"]
        step_one = self.snapshots["post-step-0001.bfs"]
        step_twenty = self.snapshots["post-step-0020.bfs"]

        forward_parameters = [item.sha256 for item in forward.arrays if item.kind == 1]
        gradient_parameters = [
            item.sha256 for item in gradients.arrays if item.kind == 1
        ]
        self.assertEqual(forward_parameters, gradient_parameters)
        self.assertGreater(
            sum(item.nonzero_values for item in forward.arrays if item.kind == 1),
            0,
        )
        self.assertEqual(
            sum(item.nonzero_values for item in forward.arrays if item.kind != 1),
            0,
        )
        self.assertGreater(
            sum(item.nonzero_values for item in gradients.arrays if item.kind == 2),
            0,
        )
        self.assertEqual(
            sum(item.nonzero_values for item in gradients.arrays if item.kind in (3, 4)),
            0,
        )
        for snapshot in (step_one, step_twenty):
            self.assertEqual(
                sum(item.nonzero_values for item in snapshot.arrays if item.kind == 2),
                0,
            )
            self.assertGreater(
                sum(item.nonzero_values for item in snapshot.arrays if item.kind in (3, 4)),
                0,
            )

    def test_rejects_header_tampering(self) -> None:
        source = (FIXTURE_DIRECTORY / "first-forward.bfs").read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tampered.bfs"
            path.write_bytes(b"BAD!" + source[4:])
            with self.assertRaisesRegex(ValueError, "magic/version"):
                train_snapshot.parse(path)


if __name__ == "__main__":
    unittest.main()
