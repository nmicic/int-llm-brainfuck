#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić

from __future__ import annotations

import unittest

from tools import fetch_input


class DatasetInspectionTests(unittest.TestCase):
    def test_inspects_unterminated_lowercase_records(self) -> None:
        summary = fetch_input.inspect(b"anna\nbob")
        self.assertEqual(summary.size, 8)
        self.assertEqual(summary.line_feeds, 1)
        self.assertEqual(summary.documents, 2)
        self.assertEqual(summary.minimum_document_bytes, 3)
        self.assertEqual(summary.maximum_document_bytes, 4)
        self.assertEqual(summary.alphabet, b"abno")

    def test_rejects_terminated_empty_cr_and_nonlowercase_records(self) -> None:
        cases = (
            b"anna\n",
            b"anna\n\nbob",
            b"anna\r\nbob",
            b"Anna\nbob",
        )
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                fetch_input.inspect(data)


if __name__ == "__main__":
    unittest.main()
