"""Check that Part 6's drawing helpers run on small inputs."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from lib import modern_llm_visuals as visuals


class ModernLlmVisualsTest(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def draw(self, function, *arguments):
        with patch.object(plt, "show"), patch.object(visuals, "display"), redirect_stdout(StringIO()):
            function(*arguments)

    def test_every_helper_draws(self):
        tokens = ["a", "b", "c"]
        rows = [torch.randn(3, 12) for _ in range(3)]
        means = torch.zeros(3)
        gate_rows = [torch.randn(3, 10) for _ in range(3)]
        ownership = np.kron(np.eye(2, dtype=int), np.ones((2, 1), dtype=int))
        self.draw(visuals.configure_plots)
        self.draw(visuals.draw_norm_panels, tokens, *rows, means, means, means)
        self.draw(visuals.draw_normalization_animation, tokens, *rows)
        self.draw(visuals.draw_gradient_norms, {"LayerNorm": 1.0, "RMSNorm": 2.0})
        self.draw(visuals.draw_gate_animation, tokens, *gate_rows)
        self.draw(visuals.draw_gqa_ownership, ownership)
        self.draw(visuals.draw_sharing_animation, 4, 2)
        self.draw(visuals.draw_kv_costs, {"MHA": (8, 4), "GQA": (4, 2), "MQA": (2, 1)})
        self.draw(visuals.draw_tensor_flow, [("Token IDs", (2, 3)), ("Logits", (2, 3, 64))])
        self.draw(visuals.draw_parameter_accounting, {"a": 1, "b": 2, "c": 3, "d": 4})


if __name__ == "__main__":
    unittest.main()
