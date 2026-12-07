"""Offline contracts for shared word-data and training templates."""

import ast
import json
from pathlib import Path
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lib.language_data import CAT_WORDS, CBOWDataset, SkipGramDataset, WindowDataset, prepare_sequence_data
from lib.language_model import TrainableLanguageModel, TrainingRun, WordEmbeddingLanguageModel


def seeded_loader(inputs, targets, batch_size=512, seed=17):
    return DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=True,
                      generator=torch.Generator().manual_seed(seed))


class WordDatasetTests(unittest.TestCase):
    def test_explicit_three_word_source_preserves_the_whole_cat_continuation(self):
        words = list(dict.fromkeys(CAT_WORDS))
        window = torch.tensor([[words.index(word) for word in CAT_WORDS]])
        source, target = prepare_sequence_data(window, 8, 9, source_width=3)
        self.assertEqual([words[index] for index in source[0]], ["the", "cat", "sat"])
        self.assertEqual(target.tolist(), [[8, words.index("on"), words.index("the"), words.index("mat"), 9]])
        for dataset_type in (CBOWDataset, SkipGramDataset):
            with self.assertRaisesRegex(ValueError, "odd width"):
                dataset_type(window)
        with self.assertRaisesRegex(ValueError, "odd width"):
            prepare_sequence_data(window, 8, 9)
        for width in (0, 6):
            with self.assertRaisesRegex(ValueError, "source_width"):
                prepare_sequence_data(window, 8, 9, source_width=width)

    def test_objective_pairs_preserve_order_repeated_ids_and_unknown_words(self):
        windows = torch.tensor([[1, 2, 3, 4, 5], [0, 3, 2, 3, 0]])
        before = windows.clone()
        cbow = CBOWDataset(windows)
        skipgram = SkipGramDataset(windows)
        self.assertEqual(cbow.inputs.tolist(), [[1, 2, 4, 5], [0, 3, 3, 0]])
        self.assertEqual(cbow.targets.tolist(), [3, 2])
        self.assertEqual(skipgram.inputs.tolist(), [3, 3, 3, 3, 2, 2, 2, 2])
        self.assertEqual(skipgram.targets.tolist(), [1, 2, 4, 5, 0, 3, 3, 0])
        for dataset in (cbow, skipgram):
            self.assertEqual(len(dataset), len(dataset.targets))
            first_input, first_target = dataset[0]
            self.assertTrue(torch.equal(first_input, dataset.inputs[0]))
            self.assertTrue(torch.equal(first_target, dataset.targets[0]))
            self.assertEqual(dataset.inputs.dtype, torch.long)
            self.assertEqual(dataset.targets.device, windows.device)
        self.assertTrue(torch.equal(windows, before))

    def test_window_width_controls_the_number_of_neighbours(self):
        for width in (3, 5, 7):
            with self.subTest(width=width):
                windows = torch.arange(2 * width).reshape(2, width)
                center = width // 2
                expected_contexts = torch.cat([windows[:, :center], windows[:, center + 1:]], dim=1)
                cbow, skipgram = CBOWDataset(windows), SkipGramDataset(windows)
                torch.testing.assert_close(cbow.inputs, expected_contexts)
                torch.testing.assert_close(cbow.targets, windows[:, center])
                torch.testing.assert_close(skipgram.inputs, windows[:, center].repeat_interleave(width - 1))
                torch.testing.assert_close(skipgram.targets, expected_contexts.flatten())

    def test_dataset_batches_match_plain_tensor_batches_with_the_same_seed(self):
        windows = torch.arange(25).reshape(5, 5)
        rng_before = torch.random.get_rng_state().clone()
        for dataset_type in (CBOWDataset, SkipGramDataset):
            dataset = dataset_type(windows)
            ours = DataLoader(dataset, batch_size=3, shuffle=True,
                              generator=torch.Generator().manual_seed(5))
            plain = seeded_loader(dataset.inputs, dataset.targets, batch_size=3, seed=5)
            for actual, expected in zip(ours, plain, strict=True):
                torch.testing.assert_close(actual[0], expected[0])
                torch.testing.assert_close(actual[1], expected[1])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))

    def test_invalid_windows_and_unimplemented_objectives_fail_explicitly(self):
        with self.assertRaises(TypeError):
            WindowDataset(torch.tensor([[1, 2, 3]]))
        for windows in (
            torch.tensor([1, 2, 3]), torch.ones((2, 4), dtype=torch.long),
            torch.ones((2, 1), dtype=torch.long), torch.empty((0, 5), dtype=torch.long),
            torch.tensor([[1, -1, 3]]),
        ):
            for dataset_type in (CBOWDataset, SkipGramDataset):
                with self.subTest(shape=windows.shape, dataset=dataset_type), self.assertRaises(ValueError):
                    dataset_type(windows)
        with self.assertRaisesRegex(TypeError, "torch.long"):
            CBOWDataset(torch.ones((2, 5)))
        self.assertRaisesRegex(TypeError, "tensor", CBOWDataset, [[1, 2, 3]])


class LoggingOptimizer(torch.optim.SGD):
    def __init__(self, parameters, learning_rate, events):
        super().__init__(parameters, lr=learning_rate)
        self.events = events

    def zero_grad(self, set_to_none=True):
        self.events.append("zero_grad")
        super().zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        self.events.append("step")
        return super().step(closure)


class LoggingLoss(nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def forward(self, logits, targets):
        self.events.append("loss")
        return nn.functional.cross_entropy(logits, targets)


class LoggingModel(TrainableLanguageModel):
    def __init__(self, events):
        super().__init__()
        self.events = events
        self.weight = nn.Parameter(torch.tensor([0.2, -0.2]))
        self.weight.register_hook(self.record_backward)

    def record_backward(self, gradient):
        self.events.append("backward")
        return gradient

    def configure_loss_function(self):
        self.events.append("configure_loss")
        return LoggingLoss(self.events)

    def configure_optimizer(self, learning_rate):
        self.events.append("configure_optimizer")
        return LoggingOptimizer(self.parameters(), learning_rate, self.events)

    def forward(self, input_ids, target_ids=None):
        if not self.training:
            raise AssertionError("The shared loop did not restore training mode.")
        self.events.append("forward")
        return input_ids.float().unsqueeze(1) * self.weight

    def targets_for_loss(self, target_ids):
        self.events.append("align_targets")
        return target_ids

    def training_loss(self, input_ids, target_ids, loss_function):
        scores = self(input_ids)
        return loss_function(scores, self.targets_for_loss(target_ids))


class TrainingTemplateTests(unittest.TestCase):
    def test_template_configures_once_and_calls_every_step_in_order(self):
        events = []
        model = LoggingModel(events)
        loader = seeded_loader(torch.tensor([1, 2]), torch.tensor([0, 1]))
        checkpoints = []

        def observe(epoch, loss):
            checkpoints.append((epoch, loss))
            events.append("epoch_end")
            model.eval()

        result = model.train_model(loader, epochs=2, on_epoch_end=observe)
        self.assertIsInstance(result, TrainingRun)
        self.assertEqual(result.losses, [loss for _, loss in checkpoints])
        self.assertEqual([epoch for epoch, _ in checkpoints], [1, 2])
        self.assertGreaterEqual(result.seconds, 0)
        self.assertEqual(events, ["configure_loss", "configure_optimizer"] + [
            "zero_grad", "forward", "align_targets", "loss", "backward", "step", "epoch_end",
        ] * 2)

    def test_injectable_loop_weights_partial_batches_by_example_count(self):
        model = LoggingModel([])
        inputs = torch.tensor([1, 2, 3, 4, 5])
        targets = torch.tensor([0, 1, 0, 1, 0])
        loader = seeded_loader(inputs, targets, batch_size=3)
        expected = nn.functional.cross_entropy(model(inputs), targets).item()
        losses = model.fit_language_model(
            loader, nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters(), lr=0), epochs=1,
        )
        self.assertAlmostEqual(losses[0], expected, places=6)

    def test_missing_hooks_and_invalid_runs_fail_explicitly(self):
        with self.assertRaises(TypeError):
            TrainableLanguageModel()
        with self.assertRaises(TypeError):
            WordEmbeddingLanguageModel(7, 4)
        model = LoggingModel([])
        loader = seeded_loader(torch.tensor([1]), torch.tensor([0]))
        with self.assertRaisesRegex(ValueError, "epoch"):
            model.train_model(loader, epochs=0)
        self.assertEqual(model.events, [])
        empty = DataLoader(TensorDataset(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)))
        with self.assertRaisesRegex(ValueError, "example"):
            model.train_model(empty, epochs=1)

    def test_epoch_observer_errors_are_not_hidden(self):
        model = LoggingModel([])
        loader = seeded_loader(torch.tensor([1]), torch.tensor([0]))

        def failing_observer(epoch, loss):
            raise RuntimeError("observer failed")

        with self.assertRaisesRegex(RuntimeError, "observer failed"):
            model.train_model(loader, epochs=1, on_epoch_end=failing_observer)


class ConsolidatedChapterTests(unittest.TestCase):
    def test_recurrent_chapter_and_companion_have_the_same_executable_source(self):
        root = Path(__file__).resolve().parents[1]
        stem = "03B-counts-to-recurrent-language-models"
        notebook = json.loads((root / f"{stem}.ipynb").read_text(encoding="utf-8"))
        code = "\n\n".join(
            "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        notebook_ast = ast.parse(code)
        companion_ast = ast.parse((root / f"{stem}.py").read_text(encoding="utf-8"))
        companion_ast.body = companion_ast.body[1:]
        self.assertEqual(ast.dump(notebook_ast), ast.dump(companion_ast))
        self.assertEqual(len({cell["id"] for cell in notebook["cells"]}), len(notebook["cells"]))

    def test_recurrent_comparison_reuses_one_window_model_and_fit(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "03B-counts-to-recurrent-language-models.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        self.assertEqual(
            len([node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "WindowLM"]),
            1,
        )
        window_initializations = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "WindowLM"
        ]
        self.assertEqual(len(window_initializations), 1)
        window_fits = [
            node for node in tree.body if isinstance(node, ast.For)
            and any(
                isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "window_model"
                for call in ast.walk(node)
            )
        ]
        self.assertEqual(len(window_fits), 1)


if __name__ == "__main__":
    unittest.main()
