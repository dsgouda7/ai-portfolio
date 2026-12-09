"""Offline checks for the toy tokenizers built in 02A and kept in lib/toy_tokenizers.py."""

import ast
import contextlib
import io
import json
from pathlib import Path
import unittest

from lib.toy_tokenizers import BPETokenizer, FrequencySortedTokenizer

CHAPTER = Path(__file__).resolve().parents[1]
PET_TEXT = " ".join([
    "the sleepy cat sat on the mat",
    "the dog sat on the rug",
    "the cat slept on the rug",
    "a sleepy dog slept on the mat",
    "the loud bark woke the cat",
    "the rough bark covered the tree",
])


def notebook_code(name):
    notebook = json.loads((CHAPTER / name).read_text(encoding="utf-8"))
    return {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}


def classes(source):
    return {node.name: ast.dump(node) for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}


class ToyTokenizerTests(unittest.TestCase):
    def test_02a_inline_classes_match_the_shared_module(self):
        module = classes((CHAPTER / "lib" / "toy_tokenizers.py").read_text(encoding="utf-8"))
        cells = notebook_code("02A-tokenization.ipynb")
        self.assertEqual(classes(cells["frequency-tokenizer-code"])["FrequencySortedTokenizer"],
                         module["FrequencySortedTokenizer"])
        self.assertEqual(classes(cells["ea513f36"])["BPETokenizer"], module["BPETokenizer"])

    def test_frequency_tokenizer_numbers_words_from_most_common(self):
        vocab = FrequencySortedTokenizer().tokenize(PET_TEXT)
        self.assertEqual(list(vocab.items())[:3], [("the", 1), ("on", 2), ("cat", 3)])
        self.assertEqual(sorted(vocab.values()), list(range(1, len(vocab) + 1)))
        self.assertNotIn("sleepyhead", vocab)

    def test_bpe_ids_are_unique_and_match_the_hand_example(self):
        self.assertEqual(
            BPETokenizer(max_vocab_size=8).tokenize("cat sat mat"),
            {"a": 0, "c": 1, "m": 2, "s": 3, "t": 4, "</w>": 5, "at": 6, "at</w>": 7},
        )
        vocab = BPETokenizer(max_vocab_size=41).tokenize(PET_TEXT)
        self.assertEqual(sorted(vocab.values()), list(range(len(vocab))))

    def test_02a_pet_notes_training_and_replays_keep_the_measured_results(self):
        cells = notebook_code("02A-tokenization.ipynb")
        namespace = {"text": PET_TEXT}
        with contextlib.redirect_stdout(io.StringIO()):
            exec("from collections import Counter\n" + cells["ea513f36"], namespace)
            exec(cells["97c1f46c"], namespace)
        self.assertEqual(len(namespace["tokenizer"].merges), 18)
        self.assertEqual(namespace["tokenizer"].merges[0], (("e", "</w>"), 13))
        self.assertEqual(namespace["sleepy_pieces"], ["sleepy</w>"])

        bpe = BPETokenizer(max_vocab_size=41)
        bpe.tokenize(PET_TEXT)
        self.assertEqual(bpe.encode("sleepy"), ["sleepy</w>"])
        self.assertEqual(bpe.encode("sleepyhead"), ["sleepy", "h", "e", "a", "d", "</w>"])
        piece_counts = []
        for budget in range(21):
            small = BPETokenizer(max_vocab_size=21 + budget)
            small.tokenize(PET_TEXT)
            piece_counts.append(len(small.encode("sleepy")))
        self.assertEqual(piece_counts, sorted(piece_counts, reverse=True))
        self.assertEqual(piece_counts[8], 5)


if __name__ == "__main__":
    unittest.main()
