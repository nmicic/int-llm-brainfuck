#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Regression tests for canonical F12 endpoint verification."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from tools import mgw_precision


ROOT = Path(__file__).resolve().parents[1]


class PrecisionEndpointTests(unittest.TestCase):
    def test_rounding_endpoints_and_half_cases(self) -> None:
        cases = (
            (mgw_precision.INT64_MAX, mgw_precision.INT64_MAX, True),
            (mgw_precision.INT64_MIN, mgw_precision.INT64_MIN, False),
            (1 << 35, 1 << 36, False),
            (-(1 << 35), -(1 << 36), False),
        )
        for source, expected, saturated in cases:
            with self.subTest(source=source):
                self.assertEqual(
                    mgw_precision.round_q1648(source, 12),
                    (expected, saturated),
                )

    def test_candidate_verifiers_accept_positive_saturation(self) -> None:
        original = ROOT / "model/model-wide.mgw"
        info = mgw_precision.parse_mgw(original)
        tensor = next(item for item in info.tensors if item.is_weight)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "source.mgw"
            candidate = directory / "candidate.mgw"
            planned = directory / "planned.mgw"

            raw = bytearray(original.read_bytes())
            struct.pack_into("<q", raw, tensor.data_offset, mgw_precision.INT64_MAX)
            source.write_bytes(raw)

            stats = mgw_precision.quantize_mgw(
                source,
                candidate,
                12,
                {tensor.name},
            )
            self.assertEqual(stats.saturations, 1)
            mgw_precision.verify_candidate(
                source,
                candidate,
                12,
                {tensor.name},
            )
            (actual,) = struct.unpack_from(
                "<q",
                candidate.read_bytes(),
                tensor.data_offset,
            )
            self.assertEqual(actual, mgw_precision.INT64_MAX)

            mgw_precision.quantize_mgw_plan(
                source,
                planned,
                48,
                {tensor.name: 12},
            )
            mgw_precision.verify_mgw_plan(
                source,
                planned,
                48,
                {tensor.name: 12},
            )

            invalid = bytearray(candidate.read_bytes())
            struct.pack_into(
                "<q",
                invalid,
                tensor.data_offset,
                mgw_precision.INT64_MAX - 1,
            )
            rejected = directory / "rejected.mgw"
            rejected.write_bytes(invalid)
            with self.assertRaises(mgw_precision.PrecisionError):
                mgw_precision.verify_candidate(
                    source,
                    rejected,
                    12,
                    {tensor.name},
                )


if __name__ == "__main__":
    unittest.main()

