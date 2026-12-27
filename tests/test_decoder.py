import unittest
from unittest.mock import patch

import torch

from kv_lab import Config, Decoder, KVCache
from kv_lab.model import causal_mask


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.cfg = Config(width=32, context=16)
        self.model = Decoder(self.cfg).eval()
        self.ids = torch.randint(self.cfg.vocab, (2, 11))

    def test_chunked_matches_full_for_mha_gqa_and_mqa(self):
        for heads in (4, 2, 1):
            model = Decoder(Config(width=32, kv_heads=heads)).double().eval()
            expected = model(self.ids)
            for chunks in ([11], [1] * 11, [5, 1, 3, 2]):
                with self.subTest(kv_heads=heads, chunks=chunks):
                    cache = KVCache(model, 2, 11)
                    actual = torch.cat([model(t, cache) for t in self.ids.split(chunks, 1)], 1)
                    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
                    self.assertEqual(cache.length, 11)

    def test_last_only_keeps_the_full_prefix_in_cache(self):
        cache = KVCache(self.model, 2, 11)
        expected = self.model(self.ids)
        for start, end in ((0, 5), (5, 11)):
            actual = self.model(self.ids[:, start:end], cache, last_only=True)
            torch.testing.assert_close(actual, expected[:, end - 1 : end])
            self.assertEqual(cache.length, end)
        self.assertEqual(self.model(self.ids, last_only=True).shape, (2, 1, self.cfg.vocab))

    def test_offset_mask(self):
        mask = causal_mask(3, 2, torch.device("cpu"))
        self.assertEqual(mask.int().tolist(), [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])

    def test_future_tokens_cannot_change_the_prefix(self):
        other = self.ids.clone()
        other[:, 5:] = (other[:, 5:] + 1) % self.cfg.vocab
        cache = KVCache(self.model, 2, 11)
        prefix = self.model(self.ids[:, :3], cache)
        suffix = self.model(other[:, 3:], cache)
        actual = torch.cat([prefix, suffix], 1)
        torch.testing.assert_close(actual[:, :5], self.model(self.ids)[:, :5])

    def test_greedy_decode_matches_recomputed_prefix(self):
        cache = KVCache(self.model, 2, 16)
        prefix = chunk = self.ids[:, :4]
        for _ in range(10):
            cached = self.model(chunk, cache)[:, -1]
            reference = self.model(prefix)[:, -1]
            torch.testing.assert_close(cached, reference)
            chunk = cached.argmax(-1, keepdim=True)
            self.assertTrue(torch.equal(chunk, reference.argmax(-1, keepdim=True)))
            prefix = torch.cat([prefix, chunk], dim=1)

    def test_allocation_is_fixed_and_reset_hides_stale_entries(self):
        cache = KVCache(self.model, 2, 12)
        ptr = cache.data.data_ptr()
        self.model(self.ids, cache)
        per_token = 2 * 2 * 2 * 2 * 8 * 4  # K,V × layers × batch × KV heads × head dim × FP32
        self.assertEqual(cache.allocated_bytes, 12 * per_token)
        self.assertEqual(cache.used_bytes, 11 * per_token)
        cache.reset()
        self.assertEqual(cache.used_bytes, 0)
        other = self.ids.flip(1)[:, :4]
        torch.testing.assert_close(self.model(other, cache), self.model(other))
        self.assertEqual(cache.data.data_ptr(), ptr)

    def test_overflow_and_incompatible_cache(self):
        cache = KVCache(self.model, 2, 5)
        self.model(self.ids[:, :4], cache)
        for model, chunk in (
            (self.model, self.ids[:, 4:6]),
            (self.model, self.ids[:1, 4:5]),
            (Decoder(self.cfg), self.ids[:, 4:5]),
            (self.model, self.ids[:, :0]),
        ):
            with self.assertRaises(ValueError):
                model(chunk, cache)
        self.assertEqual(cache.length, 4)
        self.model.double()
        with self.assertRaises(ValueError):
            self.model(self.ids[:, 4:5], cache)

    def test_failed_append_can_be_retried(self):
        cache = KVCache(self.model, 2, 11)
        self.model(self.ids[:, :4], cache)
        with patch.object(self.model.blocks[1], "forward", side_effect=RuntimeError("stop")):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                self.model(self.ids[:, 4:8], cache)
        self.assertEqual(cache.length, 4)
        actual = self.model(self.ids[:, 4:], cache)
        torch.testing.assert_close(actual, self.model(self.ids)[:, 4:])

    def test_invalid_configuration(self):
        for kwargs in (dict(width=31), dict(kv_heads=3), dict(layers=0)):
            with self.assertRaises(ValueError):
                Config(**kwargs)
