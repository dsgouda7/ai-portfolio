"""The Part 3 introduction figure helpers draw from the values they are given, without error."""

import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from lib import encoder_pretraining_visuals as figures


class FixA6FigureTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_two_routes_draws(self):
        with patch.object(plt, "show") as show:
            figures.plot_two_routes(["the", "cat", "sat"], 1)
        self.assertTrue(show.called)

    def test_pushed_towards_draws(self):
        points = np.random.default_rng(0).normal(size=(6, 2))
        with patch.object(plt, "show") as show:
            figures.plot_pushed_towards(points, points, points, [0, 1, 0, 1, 0, 1],
                                        [0, 0, 1, 1, 2, 2], ["a", "b", "c"])
        self.assertTrue(show.called)


if __name__ == "__main__":
    unittest.main()
