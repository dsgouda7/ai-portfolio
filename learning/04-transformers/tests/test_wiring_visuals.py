"""Each Part 2 wiring figure draws from small inputs without error."""

import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from lib import wiring_visuals as figures

VOCAB = ["<PAD>", "the", "cat", "sat"]


class FixA5FigureTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def check_draws(self, draw, *args, shows=1, **kwargs):
        with patch.object(plt, "show") as show:
            draw(*args, **kwargs)
        self.assertEqual(show.call_count, shows)

    def test_piece_map_draws(self):
        self.check_draws(figures.show_transformer_pieces_map)

    def test_wiring_outputs_draw_three_figures(self):
        scores = np.random.randn(3, 4)
        encoder_only = {"words": ["the", "cat", "sat"], "rows": 3, "width": 16, "in_shape": (1, 3), "out_shape": (1, 3, 16)}
        decoder_only = {"words": ["<PAD>", "the", "cat"], "width": 16, "scores": scores, "answers": ["the", "cat", "sat"],
                        "answer_ids": [1, 2, 3], "in_shape": (1, 3), "out_shape": (1, 3, 4)}
        encoder_decoder = {"source": ["the", "cat"], "target_in": ["<PAD>", "the", "cat"], "memory_rows": 2, "width": 16, "scores": scores,
                           "answers": ["the", "cat", "sat"], "answer_ids": [1, 2, 3], "source_shape": (1, 2), "target_shape": (1, 3),
                           "memory_shape": (1, 2, 16), "out_shape": (1, 3, 4)}
        self.check_draws(figures.show_what_each_wiring_produces, encoder_only, decoder_only, encoder_decoder, VOCAB, shows=3)

    def test_padding_masks_draw(self):
        keep = np.array([[True, True, False], [True, True, True]])
        self.check_draws(figures.show_padding_masks, [["the", "cat"], ["the", "cat", "sat"]], keep,
                         averages={"real_only": 2.0, "with_padding": 1.3})

    def test_graded_positions_draw(self):
        rows = [{"name": "a", "asks": "b", "color": "#2a6f97", "inputs": ["the", "cat"], "answers": ["cat", "sat"],
                 "penalties": np.array([np.nan, 1.2]), "loss": 1.2}]
        self.check_draws(figures.show_what_is_graded, rows, ["one", "two"])


if __name__ == "__main__":
    unittest.main()
