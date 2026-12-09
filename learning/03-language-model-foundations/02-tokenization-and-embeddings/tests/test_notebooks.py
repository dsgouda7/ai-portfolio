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

    def test_lookup_and_one_hot_agree(self):
        ns = self.ns
        self.assertEqual(ns["cat_row"].tolist(), [[1.0, 3.0]])
        hand_picked_table = torch.tensor([[2.0, 0.0], [1.0, 3.0], [0.0, 4.0]])   # later cells reuse `table`
        self.assertTrue(torch.equal(ns["checklist"] @ hand_picked_table, ns["cat_row"]))

    def test_training_brings_cat_and_dog_together_and_leaves_answer_rows_alone(self):
        ns = self.ns
        similarity = ns["direction_similarity"]
        self.assertLess(ns["losses"][-1], ns["losses"][0])
        self.assertGreater(similarity(ns["after"], "cat", "dog"), similarity(ns["after"], "cat", "bird"))
        self.assertTrue(torch.equal(ns["before"][ns["word_to_id"]["sat"]], ns["after"][ns["word_to_id"]["sat"]]))

    def test_learned_row_is_the_table_row_not_the_scores(self):
        ns = self.ns
        cat = ns["word_to_id"]["cat"]
        self.assertTrue(torch.equal(ns["learned_cat_row"][0], ns["model"].embedding.weight[cat]))
        self.assertEqual(tuple(ns["learned_cat_scores"].shape), (1, len(ns["words"])))

    def test_shortlist_splits_between_two_answers_and_sampling_varies(self):
        ns = self.ns
        self.assertTrue(torch.allclose(ns["animal_chances"].sum(dim=1), torch.ones(2)))
        top_two = {ns["words"][index] for index in ns["animal_chances"][0].topk(2).indices.tolist()}
        self.assertEqual(top_two, {"sat", "slept"})
        self.assertGreater(len(set(ns["sampled_words"])), 1)

    def test_one_feedback_step_changes_only_the_cat_row(self):
        ns = self.ns
        self.assertEqual(ns["nonzero_rows"], ["cat"])
        self.assertEqual(ns["changed_words"], ["cat"])
        self.assertTrue(torch.equal(ns["probe_input_ids"], ns["saved_ids"]))

    def test_padding_never_counts(self):
        ns = self.ns
        self.assertTrue(torch.allclose(ns["explicit_loss"], ns["ignore_index_loss"]))
        self.assertEqual(ns["pad_gradient"], 0.0)
        self.assertGreater(ns["real_gradient"], 0.0)
        self.assertTrue(torch.allclose(ns["ignore_index_loss"], ns["extended_loss"]))


if __name__ == "__main__":
    unittest.main()
