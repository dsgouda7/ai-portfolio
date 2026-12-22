"""Each Part 1 figure helper draws from the values it is given, without error."""

import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from lib import attention_visuals as visuals

TOKENS = ["the", "cat", "sat"]
WEIGHTS = torch.softmax(torch.randn(3, 3), dim=1)
SPEEDS = [1.0, 0.35]
POSITIONS = [0, 1, 5]
ANGLES = [[p * s for s in SPEEDS] for p in POSITIONS]
KEY = torch.tensor([0.9, 0.7, 0.2, 0.1])
TURNED_KEYS = [KEY, KEY.flip(0), KEY * 0.5, KEY, KEY, KEY]


class Part1FigureTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def check_draws(self, draw, *args):
        with patch.object(plt, "show") as show, patch.object(visuals, "display") as display:
            draw(*args)
        self.assertTrue(show.called or display.called)

    def test_every_figure_helper_draws(self):
        similarity = torch.eye(4)
        cases = [
            (visuals.show_minimal_attention, TOKENS, 1, torch.randn(3), WEIGHTS[0], torch.randn(4)),
            (visuals.plot_permutation_attention, TOKENS, WEIGHTS, WEIGHTS, [2, 1, 0]),
            (visuals.plot_additive_position, TOKENS, torch.randn(3, 4), torch.randn(3, 4)),
            (visuals.plot_counter_versus_waves, torch.randn(80, 4)),
            (visuals.plot_position_similarity, similarity, similarity),
            (visuals.plot_rope_dial, 1.5, 5),
            (visuals.plot_rope_storyboard, POSITIONS, SPEEDS, ANGLES),
            (visuals.animate_rope_dials, POSITIONS, SPEEDS, ANGLES),
            (visuals.plot_turned_key_storyboard, "cat", POSITIONS, KEY, TURNED_KEYS, SPEEDS),
            (visuals.animate_turned_key, "cat", KEY, TURNED_KEYS, SPEEDS),
            (visuals.plot_qkv_projections, TOKENS, *[torch.randn(3, 4) for _ in range(4)]),
            (visuals.plot_rope_attention, TOKENS, WEIGHTS, WEIGHTS),
        ]
        for case in cases:
            with self.subTest(figure=case[0].__name__):
                self.check_draws(*case)


if __name__ == "__main__":
    unittest.main()
