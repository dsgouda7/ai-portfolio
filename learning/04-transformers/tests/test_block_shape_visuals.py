"""Each Part 2 shape figure draws from the values it is given, without error."""

import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from lib import block_shape_visuals as figures

TOKENS = ["the", "cat", "sat"]


class BlockShapeFigureTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def check_draws(self, draw, *args):
        with patch.object(plt, "show") as show:
            draw(*args)
        self.assertTrue(show.called)

    def test_every_figure_draws(self):
        self.check_draws(figures.show_sentence_as_table, TOKENS, torch.randn(3, 8), 4, 1)
        self.check_draws(figures.show_shape_boxes, [("small", (1, 2, 3, 2))], TOKENS)
        self.check_draws(figures.show_split_into_heads, torch.arange(24).reshape(3, 8), TOKENS, 2, 1)
        self.check_draws(figures.show_symbolic_score, TOKENS, 2, 1, 0, torch.randn(4), torch.randn(4))
        allowed = ~torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
        weights = torch.softmax(torch.randn(3), dim=0)
        self.check_draws(figures.show_causal_mask, TOKENS, allowed, 1, weights, weights)

    def test_symbolic_score_uses_the_given_numbers(self):
        with patch.object(plt, "show"):
            figures.show_symbolic_score(TOKENS, 2, 1, 0, torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        texts = [t.get_text() for t in plt.gcf().axes[0].texts]
        self.assertTrue(any("+11.00" in text for text in texts))


if __name__ == "__main__":
    unittest.main()
