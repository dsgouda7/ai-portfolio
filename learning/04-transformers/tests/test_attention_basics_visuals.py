"""The Part 1 attention-basics figure helpers draw from small inputs, and the sentence helper keeps its names."""

import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from lib import attention_basics_visuals as figures

TOKENS = ["the", "cat", "sat"]
WEIGHTS = torch.softmax(torch.randn(3), dim=0)


def attend(rows):
    return torch.softmax(rows @ rows.T, dim=1) @ rows


class FixA1FigureTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def check_draws(self, draw, *args):
        with patch.object(plt, "show") as show:
            draw(*args)
        self.assertTrue(show.called)

    def test_every_figure_helper_draws(self):
        scores = [torch.randn(4), torch.randn(4)]
        cases = [
            (figures.show_first_attempt, TOKENS, 1, WEIGHTS, torch.rand(4), torch.rand(4)),
            (figures.show_question_label_message, TOKENS, 2, 1, WEIGHTS, WEIGHTS, 0.9, torch.rand(3)),
            (figures.show_shuffle_equals_reorder, TOKENS, torch.rand(3, 4), [2, 1, 0], attend),
            (figures.show_width_spread, [2, 8], scores, scores, scores, [0.3, 0.5], [0.3, 0.3]),
            (figures.show_self_share, TOKENS, torch.softmax(torch.randn(3, 3), dim=1)),
            (figures.show_value_delivery, TOKENS, 1, WEIGHTS, torch.randn(8), torch.randn(8)),
        ]
        for case in cases:
            with self.subTest(case[0].__name__):
                self.check_draws(*case)

    def test_familiar_sentence_keeps_the_names_later_cells_use(self):
        tokens, vocab, embeddings, look_up, rows, seq_len, d_input, average, swapped = figures.familiar_sentence()
        self.assertEqual((seq_len, d_input), (6, 4))
        self.assertEqual(tuple(rows.shape), (6, 4))
        self.assertEqual(sorted(vocab), ["cat", "mat", "on", "sat", "the"])
        self.assertTrue(torch.allclose(average, swapped))


if __name__ == "__main__":
    unittest.main()
