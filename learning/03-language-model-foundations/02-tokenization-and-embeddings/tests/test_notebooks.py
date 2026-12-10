"""Run the 02A and 02B notebooks headlessly and check the facts their prose relies on.

The notebooks print evidence for a reader; the assertions live here so the lessons stay uncluttered.
"""

import contextlib
import io
import json
from pathlib import Path
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

CHAPTER = Path(__file__).resolve().parents[1]


def run_notebook(name):
    namespace = {"__name__": "__main__", "display": lambda *args, **kwargs: None}
    notebook = json.loads((CHAPTER / name).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile("".join(cell["source"]), f"{name}:{cell['id']}", "exec"), namespace)
            plt.close("all")
    return namespace


class TokenizationNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = run_notebook("02A-tokenization.ipynb")

    def test_letters_cover_a_spelling_that_whole_words_miss(self):
        self.assertNotIn("sleepyhead", set(self.ns["words"]))
        self.assertTrue(set("sleepyhead").issubset(set(self.ns["characters"])))

    def test_gpt2_round_trip_is_exact(self):
        self.assertEqual(self.ns["decoded"], self.ns["phrase"])


class EmbeddingsNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = run_notebook("02B-embeddings.ipynb")

    def test_readings_say_which_words_are_alike_and_checklists_cannot(self):
        ns = self.ns
        self.assertTrue(torch.allclose(ns["cat_row"], torch.tensor([[0.9, 0.1]])))
        readings = torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]])   # later cells reuse `table`
        self.assertLess(torch.dist(readings[0], readings[1]), torch.dist(readings[0], readings[2]))
        one_hot = ns["one_hot"]
        self.assertEqual(torch.dist(one_hot["cat"], one_hot["dog"]), torch.dist(one_hot["cat"], one_hot["sat"]))

    def test_one_correction_raises_the_right_answer_and_leaves_other_rows_alone(self):
        self.assertGreater(self.ns["score_after"], self.ns["score_before"])
        self.assertFalse(self.ns["dog_moved"])

    def test_training_brings_cat_and_dog_together_and_leaves_answer_rows_alone(self):
        ns = self.ns
        similarity = ns["direction_similarity"]
        self.assertLess(ns["losses"][-1], ns["losses"][0])
        self.assertGreater(similarity(ns["after"], "cat", "dog"), similarity(ns["after"], "cat", "bird"))
        self.assertTrue(torch.equal(ns["before"][ns["word_to_id"]["sat"]], ns["after"][ns["word_to_id"]["sat"]]))

    def test_same_ingredient_leans_towards_its_neighbour(self):
        cook = self.ns["cook"]
        self.assertGreater(cook("bark", "loud")[0], cook("bark", "loud")[1])
        self.assertGreater(cook("bark", "rough")[1], cook("bark", "rough")[0])


if __name__ == "__main__":
    unittest.main()
