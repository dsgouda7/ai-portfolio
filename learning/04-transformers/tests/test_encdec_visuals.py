import unittest
from unittest import mock

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from lib import encdec_visuals


class EncdecVisualsTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_bar_chart_draws_both_writers(self):
        names = ["practice (correct earlier words)", "writing, words right"]
        with mock.patch.object(plt, "show"):
            encdec_visuals.draw_row_vs_note_bars(dict.fromkeys(names, 1.0), dict.fromkeys(names, 0.5))
        self.assertEqual(len(plt.gcf().axes[0].patches), 4)

    def test_cross_attention_table_draws_one_cell_per_step_and_word(self):
        with mock.patch.object(plt, "show"):
            encdec_visuals.draw_cross_attention_table(torch.full((3, 2), 0.5), ["a", "b"], ["x", "y", "<EOS>"])
        self.assertEqual(plt.gcf().axes[0].images[0].get_array().shape, (3, 2))


if __name__ == "__main__":
    unittest.main()
