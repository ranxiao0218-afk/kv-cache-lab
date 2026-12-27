import unittest

import torch

from kv_lab.bench import compare


class BenchTests(unittest.TestCase):
    def test_fixed_input_and_cache_size(self):
        torch.set_num_threads(1)
        for kv_heads in (1, 2, 4):
            row = compare(prompt=5, steps=3, repeats=2, kv_heads=kv_heads)
            self.assertEqual(row["cache_bytes"], 2 * 2 * kv_heads * 32 * 8 * 4)
            self.assertLess(row["max_abs_error"], 1e-5)
            for samples in row["samples_ms_per_token"].values():
                self.assertEqual(len(samples), 2)
                self.assertGreater(min(samples), 0)

    def test_invalid_lengths(self):
        for length in (0, 1024):
            with self.assertRaises(ValueError):
                compare(length, 1, 1, 2)
