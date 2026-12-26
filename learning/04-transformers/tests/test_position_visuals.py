"""Each position figure draws, and the animation player keeps the original frames."""

import math
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from lib import attention_visuals as visuals
from lib import position_visuals as figures

SPEEDS = [1.0, 0.1]
PATTERN = torch.tensor([[math.sin(p * s), math.cos(p * s)] for p in range(6) for s in SPEEDS]).reshape(6, 4)
WORDS = torch.rand(6, 4)
TOKENS = ["the", "cat", "sat", "on", "the", "mat"]
SCORES = torch.randn(8, 8)


class FixA2FigureTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def check_draws(self, draw, *args):
        with patch.object(plt, "show") as show:
            draw(*args)
        self.assertTrue(show.called)

    def test_every_figure_draws(self):
        periods = [2 * math.pi * 10000 ** (2 * pair / 16) for pair in range(8)]
        cases = [
            (figures.plot_wheel_to_waves, PATTERN[:, 0:2], 1.0, 2),
            (figures.plot_clock_hands, [0, 1, 2, 3, 4, 5], PATTERN, SPEEDS, "title"),
            (figures.plot_pattern_plus_words, TOKENS, WORDS, PATTERN, WORDS + PATTERN),
            (figures.plot_pattern_by_width, TOKENS, {4: PATTERN, 8: torch.cat([PATTERN, PATTERN], dim=1)}),
            (figures.plot_where_position_goes,),
            (figures.plot_same_gap_scores, SCORES, SCORES, 3),
            (figures.plot_same_gap_arrows, [(torch.rand(2), torch.rand(2))] * 3, [(torch.rand(2), torch.rand(2))] * 3, [0, 4, 7], 2),
            (figures.plot_shared_hand_values, [4, 10], 20, 1),
            (figures.plot_real_size_hands, periods, 4098, 3, [math.cos(p / 10) for p in range(60)], [1, 10, 50]),
        ]
        for case in cases:
            with self.subTest(figure=case[0].__name__):
                self.check_draws(*case)

    def test_player_reuses_the_animation_frames(self):
        shown = []
        with patch.object(figures, "display", lambda bundle, **kwargs: shown.append(bundle)):
            figures.show_with_controls(visuals.animate_rope_dials, [0, 1, 2], SPEEDS, [[0, 0], [1, 0.1], [2, 0.2]])
        html = shown[0]["text/html"]
        self.assertEqual(html.count("data:image/png;base64"), 3)
        for word in ["Play", "Step back", "Step forward", "Slower", "Faster"]:
            self.assertIn(word, html)


if __name__ == "__main__":
    unittest.main()
