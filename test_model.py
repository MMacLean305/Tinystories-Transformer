import unittest

import torch
from torch.nn import functional as F

from model import ModelConfig, Transformer
from train import chunks


class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = Transformer(ModelConfig(12, 3, 2, 6, 32))
        self.ids = torch.randint(32, (2, 6))

    def test_causality(self):
        changed = self.ids.clone()
        changed[:, 3:] = (changed[:, 3:] + 1) % 32
        original = self.model(self.ids)
        self.assertEqual(original.shape, (2, 6, 32))
        torch.testing.assert_close(original[:, :3], self.model(changed)[:, :3])

    def test_shift_and_gradients(self):
        loss = self.model.get_loss_on_batch(self.ids)
        logits = self.model(self.ids)
        expected = torch.stack([
            F.cross_entropy(logits[:, i], self.ids[:, i + 1]) for i in range(5)
        ]).mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for parameter in self.model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_greedy_window(self):
        result = self.model.generate(self.ids, 3)
        torch.testing.assert_close(result[:, :6], self.ids)
        for i in range(3):
            scores = self.model(result[:, i:i + 6])[:, -1]
            torch.testing.assert_close(result[:, i + 6], scores.argmax(-1))

    def test_context_limit(self):
        with self.assertRaises(ValueError):
            self.model(self.ids.repeat(1, 2))

    def test_original_size(self):
        model = Transformer(ModelConfig(48, 3, 2, 64, 50257))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4884384)

    def test_packing(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens):
                return list(map(int, text))

        rows = [{"text": "12"}, {"text": "34567"}]
        self.assertEqual(list(chunks(rows, Tokenizer(), 3)), [[1, 2, 3], [4, 5, 6]])


if __name__ == "__main__":
    unittest.main()
