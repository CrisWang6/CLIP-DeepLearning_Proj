"""Small CPU checks for the math used in the report."""

import math
import unittest

import torch

from src.experiment import tune
from src.project import confidence_features, gate_scores, make_gate
from src.scoring import cache_logits, compute_scores, score_branches


class MethodTests(unittest.TestCase):
    def test_zero_cache_weight(self):
        x = torch.eye(2)
        text, _, scores = compute_scores(x, x, x, torch.tensor([0, 1]), 0, 2)
        torch.testing.assert_close(text, 100 * x)
        torch.testing.assert_close(scores, text)

    def test_votes_add_by_class(self):
        affinity = torch.tensor([[1., 0., 1.]])
        values = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
        result = cache_logits(affinity, values, beta=2)
        torch.testing.assert_close(result, torch.tensor([[1 + math.exp(-2), 1.]]))

    def test_mask_removes_every_view_of_the_same_photo(self):
        queries = torch.tensor([[1., 0.], [1., 0.]])
        keys = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [0., 1.]])
        labels = torch.tensor([0, 0, 0, 1])
        _, cache = score_branches(queries, keys, labels, torch.eye(2), 1.,
                                  ['a', 'a'], ['a', 'a', 'b', 'c'], True)
        expected = torch.tensor([[1., math.exp(-1)]]).repeat(2, 1)
        torch.testing.assert_close(cache, expected)

    def test_confidence_and_control(self):
        scores = torch.tensor([[0., 0.], [3., 0.]])
        features = confidence_features(scores, scores)
        self.assertEqual(features.shape, (2, 7))
        torch.testing.assert_close(features[0], torch.tensor([.5, 0., 1., .5, 0., 1., 1.]))
        _, alpha = gate_scores(make_gate(True), scores, scores, constant=True)
        self.assertEqual(alpha[0].item(), alpha[1].item())
        self.assertEqual(sum(p.numel() for p in make_gate().parameters()), 145)

    def test_validation_tie(self):
        x = torch.eye(2)
        grid = {'alpha_grid': [2, 0], 'beta_grid': [3, 1]}
        best, rows = tune(x, torch.tensor([0, 1]), x, x, x, grid)
        self.assertEqual(len(rows), 4)
        self.assertEqual((best['alpha'], best['beta']), (0, 1))


if __name__ == '__main__':
    unittest.main()
