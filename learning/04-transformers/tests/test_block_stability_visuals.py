"""Each Part 2 stability figure helper draws from the values it is given, without error."""

import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from lib import block_stability_visuals as figures

LABELS = ["b1\nattn", "b1\nFFN"]


class FixA4FigureTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def check_draws(self, draw, *args):
        with patch.object(plt, "show") as show:
            draw(*args)
        self.assertTrue(show.called)

    def test_every_figure_helper_draws(self):
        rows = np.random.default_rng(0).normal(size=(3, 16))
        cases = [
            (figures.plot_prenorm_block, 4.0, 4.0, 0.7, 4.1),
            (figures.plot_stream_vs_copy, LABELS, [4.0, 4.1], [4.0, 4.0], [20.0, 20.1], [4.0, 4.0], 5),
            (figures.plot_dropout_places, {"embedding": 0, "attention weights": 1, "update": 2, "inside FFN": 0}, 0.1),
            (figures.plot_fan_in_fan_out, 5, 3),
            (figures.plot_weight_range_vs_width, [4, 16],
             {"fixed +-1": [1, 1], "PyTorch default": [0.5, 0.25]}, {"fixed +-1": [1.1, 2.2], "PyTorch default": [0.6, 0.6]}),
            (figures.checklist, ["twins", "scale"], ["scale"], ["depth"]),
            (figures.plot_row_through_blocks, "sat", rows, [1.0, 0.8], [1.0, 0.9, 0.8], [1.0, -0.1, 0.2], 1e-7),
            (figures.plot_start_loss, [8, 32100], [2.08, 10.38], ["PyTorch default", "Xavier"],
             {"PyTorch default": [2.2, 10.5], "Xavier": [2.9, 10.4]}),
        ]
        for case in cases:
            with self.subTest(figure=case[0].__name__):
                self.check_draws(*case)


if __name__ == "__main__":
    unittest.main()
