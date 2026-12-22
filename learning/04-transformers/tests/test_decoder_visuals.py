import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lib.decoder_visuals import draw_loss_curves


class DecoderVisualsTest(unittest.TestCase):
    def test_draw_loss_curves_draws_a_figure(self):
        plt.close("all")
        draw_loss_curves([2.0, 1.0, 0.5], [2.0, 0.5, 0.01], floor=0.43)
        self.assertEqual(len(plt.gcf().axes[0].lines), 3)
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
