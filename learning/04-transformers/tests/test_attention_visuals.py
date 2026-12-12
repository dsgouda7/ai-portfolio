"""Check that extracted visuals use the caller's results, not notebook globals."""

from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from lib import attention_visuals as visuals


class NotebookSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chapter_dir = Path(__file__).resolve().parents[1]
        cls.notebook_path = cls.chapter_dir / "01-attention-and-position.ipynb"
        notebook = json.loads(cls.notebook_path.read_text(encoding="utf-8"))
        setup = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
        cls.setup_source = "".join(setup["source"])

    def run_setup(self, directory, notebook_path=None):
        source = "from pathlib import Path\n"
        if notebook_path is not None:
            source += f"__vsc_ipynb_file__ = {str(notebook_path)!r}\n"
        source += self.setup_source
        source += (
            "\nassert Path(visuals.__file__).resolve() == "
            f"Path({str(self.chapter_dir / 'lib' / 'attention_visuals.py')!r})\n"
        )
        return subprocess.run(
            [sys.executable, "-E", "-c", source],
            cwd=directory, capture_output=True, text=True, timeout=60,
        )

    def test_setup_finds_helpers_from_repository_lesson_and_editor_directories(self):
        with tempfile.TemporaryDirectory() as external:
            for directory, notebook_path in [
                (self.chapter_dir.parents[1], None),
                (self.chapter_dir, None),
                (external, self.notebook_path),
            ]:
                with self.subTest(directory=directory):
                    result = self.run_setup(directory, notebook_path)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_setup_explains_when_helper_directory_cannot_be_found(self):
        with tempfile.TemporaryDirectory() as external:
            result = self.run_setup(external)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FileNotFoundError", result.stderr)
        self.assertIn("Start this notebook from the repository root", result.stderr)

    def test_rerunning_setup_picks_up_helpers_added_after_first_import(self):
        with tempfile.TemporaryDirectory() as chapter:
            helper = Path(chapter) / "lib" / "attention_visuals.py"
            helper.parent.mkdir()
            (helper.parent / "__init__.py").write_text("", encoding="utf-8")
            helper.write_text("def configure_plots():\n    pass\n", encoding="utf-8")
            notebook = str(Path(chapter) / "lesson.ipynb")
            # Same kernel session: run setup, add a helper on disk, run setup again.
            source = (
                f"__vsc_ipynb_file__ = {notebook!r}\n"
                + self.setup_source
                + "\nassert not hasattr(visuals, 'added_later')\n"
                + f"open({str(helper)!r}, 'a').write('\\ndef added_later():\\n    return 1\\n')\n"
                + self.setup_source
                + "\nassert visuals.added_later() == 1\n"
            )
            result = subprocess.run([sys.executable, "-E", "-c", source], cwd=chapter,
                                    capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


class MultiHeadBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "01-attention-and-position.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cls.sources = {
            cell["id"]: "".join(cell["source"])
            for cell in notebook["cells"]
            if cell.get("id") in {"heads-shared-compute", "heads-independent-compute"}
        }

    def run_examples(self, cat_score):
        shared_source = self.sources["heads-shared-compute"]
        assignment = "shared_cat_score = 0.0"
        self.assertEqual(shared_source.count(assignment), 1)
        shared_source = shared_source.replace(assignment, f"shared_cat_score = {cat_score}")
        state = {"torch": torch, "math": math}
        with redirect_stdout(io.StringIO()):
            exec(shared_source, state)
            exec(self.sources["heads-independent-compute"], state)
        return state

    def test_shared_preference_helps_one_clue_at_the_expense_of_the_other(self):
        equal = self.run_examples(0.0)
        favor_cat = self.run_examples(2.2)
        torch.testing.assert_close(equal["shared_clues"], torch.tensor([5.0, 5.0]))
        self.assertGreater(favor_cat["shared_clues"][0].item(), 7.0)
        self.assertLess(favor_cat["shared_clues"][1].item(), 3.0)

    def test_independent_lookups_keep_opposite_preferences_when_shared_choice_changes(self):
        equal = self.run_examples(0.0)
        favor_cat = self.run_examples(2.2)
        self.assertGreater(equal["who_weights"][0].item(), 0.89)
        self.assertGreater(equal["where_weights"][1].item(), 0.89)
        self.assertGreater(equal["separate_clues"].min().item(), 7.0)
        torch.testing.assert_close(equal["separate_clues"], favor_cat["separate_clues"])


class AttentionVisualTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_query_change_reaches_storyboard_and_every_animation_stage(self):
        tokens = ["the", "cat", "mat"]
        scores = torch.tensor([0.1, 0.7, 0.8], requires_grad=True)
        weights = torch.softmax(scores, dim=0)
        context = torch.tensor([0.4, 0.9], requires_grad=True)
        originals = [tensor.detach().clone() for tensor in (scores, weights, context)]
        titles, stage_values = [], []

        def capture_storyboard():
            axes = plt.gcf().axes
            self.assertEqual(axes[0].get_title(), "1. Pick the query: mat")
            np.testing.assert_allclose(axes[0].collections[-1].get_offsets(), [[2, 0]])
            np.testing.assert_allclose([bar.get_height() for bar in axes[1].patches], originals[0])

        def capture_animation(fig, draw_frame, *, frames, **kwargs):
            for frame in range(frames):
                draw_frame(frame)
                titles.append(fig.axes[0].get_title())
                stage_values.append([bar.get_height() for bar in fig.axes[0].patches])

            def encode(**kwargs):
                self.assertFalse(plt.fignum_exists(fig.number))
                return "<div>animation</div>"

            return Mock(to_jshtml=Mock(side_effect=encode))

        with patch.object(visuals.plt, "show", side_effect=capture_storyboard), \
                patch.object(visuals, "FuncAnimation", side_effect=capture_animation), \
                patch.object(visuals, "display"):
            visuals.show_minimal_attention(tokens, 2, scores, weights, context)

        self.assertIn("mat asks", titles[0])
        self.assertIn("compare mat", titles[1])
        for actual, expected in zip(stage_values[1:], originals):
            np.testing.assert_allclose(actual, expected)
        for actual, expected in zip((scores, weights, context), originals):
            torch.testing.assert_close(actual.detach(), expected)

    def test_rope_storyboard_and_animation_draw_the_supplied_angles(self):
        positions = [2, 7]
        speeds = np.array([0.5, 0.1])
        angles = np.array([[0.2, 0.4], [0.7, 0.9]])
        original = angles.copy()

        def assert_tips(axes, row):
            for axis, angle in zip(axes, angles[row]):
                tip = axis.patches[1].get_xy()[0]
                np.testing.assert_allclose(tip, [math.cos(angle), math.sin(angle)], atol=1e-12)

        def capture_storyboard():
            axes = np.array(plt.gcf().axes).reshape(len(speeds), len(positions))
            for column, position in enumerate(positions):
                self.assertEqual(axes[0, column].get_title(), f"position {position}")
                assert_tips(axes[:, column], column)

        def capture_animation(fig, draw_frame, *, frames, **kwargs):
            self.assertEqual(frames, len(positions))
            for frame, position in enumerate(positions):
                draw_frame(frame)
                assert_tips(fig.axes, frame)
                self.assertEqual(fig._suptitle.get_text(),
                                 f"Attempt 3: RoPE dials at token position {position}")
            return Mock(to_jshtml=Mock(return_value="<div>animation</div>"))

        with patch.object(visuals.plt, "show", side_effect=capture_storyboard):
            visuals.plot_rope_storyboard(positions, speeds, angles)
        with patch.object(visuals, "FuncAnimation", side_effect=capture_animation), \
                patch.object(visuals, "display"):
            visuals.animate_rope_dials(positions, speeds, angles)
        np.testing.assert_array_equal(angles, original)

    def test_turned_key_animation_draws_supplied_numbers_for_every_position(self):
        original_vector = torch.tensor([0.95, 0.75, 0.15, 0.10])
        turned_by_position = [original_vector, torch.tensor([-0.75, 0.95, -0.10, 0.15])]

        def capture_animation(fig, draw_frame, *, frames, **kwargs):
            self.assertEqual(frames, len(turned_by_position))
            for position, turned_vector in enumerate(turned_by_position):
                draw_frame(position)
                turned_pairs = turned_vector.numpy().reshape(-1, 2)
                for axis, turned in zip(fig.axes, turned_pairs):
                    # Patch 0 is the length circle, 1 the unturned arrow, 2 the turned arrow.
                    np.testing.assert_allclose(axis.patches[2].get_xy()[0], turned, atol=1e-6)
                numbers = ", ".join(f"{v:+.2f}" for v in turned_vector.tolist())
                self.assertEqual(fig._suptitle.get_text(),
                                 f"cat's key at position {position}: [{numbers}]")
            return Mock(to_jshtml=Mock(return_value="<div>animation</div>"))

        with patch.object(visuals, "FuncAnimation", side_effect=capture_animation), \
                patch.object(visuals, "display"):
            visuals.animate_turned_key("cat", original_vector, turned_by_position, [1.0, 0.35])


if __name__ == "__main__":
    unittest.main()
