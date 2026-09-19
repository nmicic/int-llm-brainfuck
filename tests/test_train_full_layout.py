#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Static lifetime and tape-fit gates for the complete Phase 2 trainer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gen_train_full import (  # noqa: E402
    TRAINER_ADAM_BLOCK_WORDS,
    TRAINING_STEPS,
    full_training_layout,
    training_transient_reset_region,
)
from gen_microgpt_train import export_workspace, render_map  # noqa: E402
from layout import TAPE_CELLS  # noqa: E402
from train_export import TrainingExportOperations  # noqa: E402
from train_preprocess import TOKEN_RECORD_BYTES  # noqa: E402


class CompleteTrainingLayoutTests(unittest.TestCase):
    def test_all_lifetimes_fit_fixed_machine_profile(self) -> None:
        layout = full_training_layout()
        update_high = max(
            region.end
            for region in layout.update.backward.forward.tape.regions
        )
        init_high = max(
            region.end for region in layout.initialization.tape.regions
        )
        self.assertEqual(TRAINER_ADAM_BLOCK_WORDS, 512)
        self.assertEqual(update_high, 2_751_352)
        self.assertEqual(init_high, 2_630_375)
        self.assertLess(update_high, layout.persistent_start)
        self.assertLess(init_high, layout.persistent_start)
        self.assertEqual(
            layout.token_records.length,
            TRAINING_STEPS * TOKEN_RECORD_BYTES,
        )
        self.assertEqual(layout.records_for_steps(1).length, 10)
        self.assertEqual(layout.records_for_steps(20).length, 200)
        self.assertEqual(layout.records_for_steps(5_000).length, 50_000)
        self.assertEqual(layout.high_water, 4_187_190)
        self.assertEqual(TAPE_CELLS - layout.high_water, 7_114)

    def test_selection_workspace_is_a_bounded_lifetime_view(self) -> None:
        layout = full_training_layout()
        self.assertEqual(
            layout.selection.region.start, layout.dataset.traveling.start
        )
        self.assertLessEqual(
            layout.selection.region.end, layout.dataset.traveling.end
        )
        self.assertLess(
            layout.selection.region.end, layout.persistent_start
        )

    def test_training_handoff_resets_every_dead_initialization_overlap(self) -> None:
        layout = full_training_layout()
        reset = training_transient_reset_region(layout)
        training = layout.update.backward.forward
        update_high = max(region.end for region in training.tape.regions)
        self.assertEqual(reset.start, training.parameters.end)
        self.assertEqual(reset.start, 114_200)
        self.assertEqual(reset.end, update_high)
        self.assertEqual(reset.end, 2_751_352)
        self.assertLessEqual(layout.initialization.traveling.end, reset.end)
        self.assertLessEqual(reset.end, layout.persistent_start)
        for persistent in (
            layout.token_records,
            layout.tokenizer_seen,
            layout.tokenizer_config,
            layout.rng_state,
            layout.math_pi,
            layout.sample_index,
            layout.sample_name_length,
            layout.sample_name,
            layout.sample_index_length,
            layout.sample_index_digits,
        ):
            self.assertLessEqual(reset.end, persistent.start)

    def test_complete_map_records_training_handoff_reset(self) -> None:
        tape_map = render_map(full_training_layout())
        self.assertIn("training_transient_reset_start=114200\n", tape_map)
        self.assertIn(
            "training_transient_reset_end_exclusive=2751352\n", tape_map
        )

    def test_preprocess_controls_keep_output_out_of_conditional_flags(self) -> None:
        layout = full_training_layout()
        self.assertEqual(
            layout.preprocess.run.start, layout.dataset.invalid.start
        )
        self.assertNotEqual(
            layout.preprocess.invalid.start, layout.dataset.output_byte.start
        )
        self.assertEqual(
            layout.training_step.start,
            layout.update.constants["schedule_step"].start,
        )
        self.assertEqual(layout.preprocess.run.length, 1)
        self.assertEqual(layout.preprocess.invalid.length, 1)
        self.assertEqual(layout.training_step.length, 8)

    def test_export_reuses_dead_adam_workspace_without_growing_tape(self) -> None:
        layout = full_training_layout()
        workspace = export_workspace(layout)
        self.assertEqual(workspace.controls, layout.update.adam.controls)
        self.assertEqual(workspace.scratch, layout.update.adam.scratch)
        self.assertEqual(workspace.max_count, TRAINER_ADAM_BLOCK_WORDS)
        self.assertGreaterEqual(
            workspace.lane_count,
            TrainingExportOperations.ROUND_LANES,
        )
        self.assertLessEqual(workspace.scratch.end, layout.persistent_start)

    def test_post_training_sample_buffers_are_bounded(self) -> None:
        layout = full_training_layout()
        self.assertEqual(layout.sample_index.length, 8)
        self.assertEqual(layout.sample_name_length.length, 1)
        self.assertEqual(layout.sample_name.length, 8)
        self.assertEqual(layout.sample_index_length.length, 1)
        self.assertEqual(layout.sample_index_digits.length, 20)
        for region in (
            layout.sample_index,
            layout.sample_name_length,
            layout.sample_name,
            layout.sample_index_length,
            layout.sample_index_digits,
        ):
            self.assertLessEqual(region.end, TAPE_CELLS)


if __name__ == "__main__":
    unittest.main()
