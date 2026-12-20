"""Small correctness checks for the comparison harness.

Run with: python test_harness.py
"""

from __future__ import annotations

import unittest

import torch

from data import load_data, next_char_windows
from flops import mfu, train_flops_per_step
from model import ModelConfig, build_model, count_parameters, shared_state_equal


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_data()

    def test_splits_are_disjoint_and_complete(self) -> None:
        d = self.data
        self.assertEqual(
            d.train.numel() + d.val.numel() + d.test.numel(), d.total_chars
        )
        self.assertEqual(d.train_range[1], d.val_range[0])
        self.assertEqual(d.val_range[1], d.test_range[0])
        self.assertNotIn(d.mask_token_id, set(d.train.tolist()))

    def test_same_vocab_mask_and_parameter_count(self) -> None:
        cfg = ModelConfig(
            vocab_size=self.data.vocab_size, n_layer=2, n_embd=32, n_head=2, block_size=16
        )
        ar = build_model(cfg, "ar", seed=0)
        diff = build_model(cfg, "diffusion", seed=0)
        self.assertEqual(count_parameters(ar), count_parameters(diff))
        self.assertEqual(ar.mask_token_id, self.data.mask_token_id)
        self.assertTrue(shared_state_equal(cfg, seed=0))

    def test_diffusion_step_has_more_flops_than_causal_ar(self) -> None:
        cfg = ModelConfig(vocab_size=66, n_layer=2, n_embd=64, n_head=2, block_size=32)
        ar = train_flops_per_step(cfg, 16, "ar")
        diff = train_flops_per_step(cfg, 16, "diffusion")
        self.assertGreater(diff, ar)
        self.assertGreater(ar, 0)

    def test_next_char_windows_target_is_following_char(self) -> None:
        region = torch.arange(20)
        prefix, target = next_char_windows(region, context_len=4, stride=3)
        self.assertEqual(prefix.shape[1], 4)
        self.assertEqual(int(target[0]), 4)
        self.assertEqual(int(prefix[1, 0]), 3)
        self.assertEqual(int(target[1]), 7)

    def test_mfu(self) -> None:
        self.assertAlmostEqual(mfu(65e12, 1.0, 65.0), 1.0)
        self.assertIsNone(mfu(1.0, 1.0, None))


if __name__ == "__main__":
    unittest.main()
