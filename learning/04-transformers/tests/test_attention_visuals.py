"""Check that extracted visuals use the caller's results, not notebook globals."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock, patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from lib import attention_visuals as visuals
from lib import attention_slices as slices
from lib import corpus
from lib import score_scaling as scaling
from lib import score_walkthrough as walkthrough

LESSON = Path(__file__).resolve().parents[1]
PART_NOTEBOOKS = ["02-complete-transformer-block.ipynb", "03-encoder-only-masked-language-model.ipynb",
                  "04-decoder-only-language-model.ipynb", "05-encoder-decoder-and-cross-attention.ipynb"]


def lesson_cells(names=PART_NOTEBOOKS, kind=None):
    """Map cell id to source across the named notebooks (ids are unique across the stage)."""
    cells = {}
    for name in names:
        for cell in json.loads((LESSON / name).read_text(encoding="utf-8"))["cells"]:
            if kind is None or cell["cell_type"] == kind:
                assert cell["id"] not in cells, f"duplicate cell id {cell['id']}"
                cells[cell["id"]] = "".join(cell["source"])
    return cells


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
            (helper.parent / "attention_slices.py").write_text("", encoding="utf-8")
            (helper.parent / "score_scaling.py").write_text("", encoding="utf-8")
            (helper.parent / "score_walkthrough.py").write_text("", encoding="utf-8")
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
            if cell.get("id") in {
                "heads-shared-compute", "heads-independent-compute", "heads-sequence-compute",
                "heads-score-products", "heads-value-contribution",
            }
        }

    def test_pairwise_score_is_not_a_probability_and_its_weight_scales_every_value_entry(self):
        state = {"torch": torch, "math": math, "walkthrough": walkthrough,
                 "TOKENS": ["the", "cat", "sat", "on", "the", "mat"]}
        with redirect_stdout(io.StringIO()):
            for name in ["heads-score-products", "heads-value-contribution"]:
                exec(self.sources[name], state)
        self.assertEqual(tuple(state["products"].shape), (8,))
        self.assertEqual(tuple(state["sat_scores"].shape), (6,))
        self.assertEqual(tuple(state["sat_weights"].shape), (6,))
        self.assertAlmostEqual(state["sat_weights"].sum().item(), 1.0)
        self.assertAlmostEqual(state["raw_score"].item(), 2.27)
        self.assertAlmostEqual(state["scaled_score"].item(), 0.8025661966467313)
        self.assertAlmostEqual(state["cat_weight"].item(), 0.23278924694603131)
        torch.testing.assert_close(state["sat_scores"][1], state["scaled_score"])
        self.assertEqual(tuple(state["cat_share"].shape), (8,))
        torch.testing.assert_close(
            state["cat_share"],
            torch.tensor([2.3278924695, 1.8623139756, 2.0951032225, 1.6295247286,
                          0.2327892469, 0.4655784939, 0.2327892469, 0.2327892469],
                         dtype=torch.float64),
        )

    def run_examples(self, cat_score, head_b_cat_score=0.0):
        shared_source = self.sources["heads-shared-compute"]
        assignment = "shared_cat_score = 0.0"
        self.assertEqual(shared_source.count(assignment), 1)
        shared_source = shared_source.replace(assignment, f"shared_cat_score = {cat_score}")
        independent_source = self.sources["heads-independent-compute"]
        assignment = "head_b_cat_score = 0.0"
        self.assertEqual(independent_source.count(assignment), 1)
        independent_source = independent_source.replace(
            assignment, f"head_b_cat_score = {head_b_cat_score}"
        )
        state = {"torch": torch, "math": math}
        with redirect_stdout(io.StringIO()):
            exec(shared_source, state)
            exec(independent_source, state)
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
        self.assertGreater(equal["head_a_weights"][0].item(), 0.89)
        self.assertGreater(equal["head_b_weights"][1].item(), 0.89)
        self.assertGreater(equal["toy_joined"][0].item(), 7.0)
        self.assertGreater(equal["toy_joined"][3].item(), 7.0)
        self.assertLess(equal["toy_joined"][1].item(), 3.0)
        self.assertLess(equal["toy_joined"][2].item(), 3.0)
        torch.testing.assert_close(equal["toy_joined"], favor_cat["toy_joined"])

    def test_changing_Bs_weights_only_changes_Bs_destination_slice(self):
        original = self.run_examples(0.0)
        changed = self.run_examples(0.0, head_b_cat_score=2.2)
        torch.testing.assert_close(changed["toy_joined"][:2], original["slice_a"])
        torch.testing.assert_close(changed["toy_joined"][2:], torch.tensor([5.0, 5.0]))
        self.assertFalse(torch.allclose(changed["toy_joined"][2:], original["slice_b"]))

    def test_each_source_vector_is_scaled_then_added_by_slot_inside_its_own_slice(self):
        values = torch.tensor([[4.0, 2.0], [1.0, 3.0]])
        weights = torch.tensor([[0.8, 0.2], [0.3, 0.7]])
        messages, partials = slices.record_slice_messages(values, weights)
        torch.testing.assert_close(messages, torch.tensor([
            [[3.2, 1.6], [0.2, 0.6]],
            [[1.2, 0.6], [0.7, 2.1]],
        ]))
        torch.testing.assert_close(partials[0], torch.zeros(2, 2))
        torch.testing.assert_close(partials[1], messages[:, 0])
        torch.testing.assert_close(partials[-1], torch.tensor([[3.4, 2.2], [1.9, 2.7]]))

    def test_every_query_uses_each_heads_own_projected_rows(self):
        state = self.run_examples(0.0)
        torch.manual_seed(19)
        state.update(Q=torch.randn(6, 8), K=torch.randn(6, 8), V=torch.randn(6, 8))
        state.update(TOKENS=["the", "cat", "sat", "on", "the", "mat"], x=torch.zeros(6, 8))
        with redirect_stdout(io.StringIO()):
            exec(self.sources["heads-sequence-compute"], state)
        for head in range(2):
            columns = slice(head * 4, (head + 1) * 4)
            queries, keys, values = [state[name][:, columns] for name in ["Q", "K", "V"]]
            expected_routes = torch.softmax(queries @ keys.T / math.sqrt(4), dim=1)
            torch.testing.assert_close(state["head_weights"][head], expected_routes)
            torch.testing.assert_close(state["head_results"][head], expected_routes @ values)
        torch.testing.assert_close(
            state["joined_results"],
            torch.cat([state["head_results"][0], state["head_results"][1]], dim=1),
        )
        self.assertEqual(tuple(state["head_weights"].shape), (2, 6, 6))
        self.assertEqual(tuple(state["head_results"].shape), (2, 6, 4))
        self.assertEqual(tuple(state["joined_results"].shape), (6, 8))
        torch.testing.assert_close(state["head_weights"].sum(dim=2), torch.ones(2, 6))


    def test_slice_recipe_helper_prints_and_draws_both_joined_rows(self):
        state = self.run_examples(0.0)
        output = io.StringIO()
        with redirect_stdout(output), patch.object(slices, "display") as shown:
            slices.show_slice_recipes(
                state["head_a_weights"], state["head_b_weights"], state["clue_values"])
        self.assertEqual(output.getvalue().count("joined row:"), 2)
        self.assertEqual(len(re.findall(r"slice-animation", shown.call_args.args[0]["text/html"])), 1)
        _, partials = slices.record_slice_messages(
            state["clue_values"], torch.stack([state["head_a_weights"], state["head_b_weights"]]))
        torch.testing.assert_close(partials[-1].reshape(-1), state["toy_joined"])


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

    def test_mixing_animation_keeps_fixed_rows_and_exact_source_and_joined_values(self):
        weights = torch.tensor([
            [[0.8, 0.2], [0.8, 0.2]],
            [[0.8, 0.2], [0.3, 0.7]],
        ])
        values = torch.tensor([[4.0, 2.0], [1.0, 3.0]])
        messages = weights[:, :, :, None] * values[None, None]
        partials = torch.stack([
            torch.zeros(2, 2, 2), messages[:, :, 0], messages.sum(dim=2),
        ], dim=1)
        titles = ["shared recipe", "independent recipes"]
        with patch.object(slices, "display") as output:
            slices.show_mixing_slices(titles, weights, values, messages, partials)
        bundle = output.call_args.args[0]
        match = re.search(r'<script type="application/json" data-frames>(.*?)</script>',
                          bundle["text/html"], re.S)
        frames = json.loads(match.group(1))
        self.assertEqual(len(frames), 12)
        positions = None
        for frame, source in enumerate(frames):
            case, stage = divmod(frame, 6)
            svg = ET.fromstring(source)
            roles = {node.get("data-role"): node for node in svg.iter() if node.get("data-role")}
            current_positions = {name: (node.get("x"), node.get("y")) for name, node in roles.items()}
            if positions is None:
                positions = current_positions
            self.assertEqual(current_positions, positions)
            for head, name in enumerate("AB"):
                for source_index, token in enumerate(["cat", "mat"]):
                    text = roles[f"message-{name}-{token}"].text
                    self.assertIn(f"{weights[case, head, source_index]:.4f} x V", text)
                    if stage > source_index:
                        expected = messages[case, head, source_index]
                        self.assertIn(f"[{expected[0]:.2f}, {expected[1]:.2f}]", text)
                    else:
                        self.assertIn("not added", text)
                if stage:
                    text = roles[f"sum-{name}"].text.strip("[]")
                    np.testing.assert_allclose(
                        [float(value) for value in text.split(",")],
                        partials[case, min(stage, 2), head], atol=0.005,
                    )
                joined = roles[f"joined-{name}"].text
                if stage >= 3 + head:
                    np.testing.assert_allclose(
                        [float(value) for value in joined.split(",")],
                        partials[case, -1, head], atol=0.005,
                    )
                else:
                    self.assertIn("_", joined)
        self.assertEqual(bundle["image/svg+xml"], frames[-1])

    def test_head_animation_visits_each_word_with_its_recorded_weights_and_slices(self):
        tokens = ["the", "cat", "sat", "on", "the", "mat"]
        weights = torch.softmax(torch.arange(72.0).reshape(2, 6, 6).sin(), dim=2)
        results = torch.arange(48.0).reshape(2, 6, 4) / 5
        with patch.object(slices, "display") as output:
            slices.show_head_slices(tokens, weights, results)
        bundle = output.call_args.args[0]
        match = re.search(r'<script type="application/json" data-frames>(.*?)</script>',
                          bundle["text/html"], re.S)
        frames = json.loads(match.group(1))
        self.assertEqual(len(frames), len(tokens))
        for query, source in enumerate(frames):
            svg = ET.fromstring(source)
            self.assertEqual(svg.get("aria-label"), f"Query: {tokens[query]} (position {query})")
            roles = {node.get("data-role"): node for node in svg.iter() if node.get("data-role")}
            for head, name in enumerate("AB"):
                for token_index in range(len(tokens)):
                    self.assertAlmostEqual(
                        float(roles[f"weight-{name}-{token_index}"].text),
                        weights[head, query, token_index].item(), delta=0.0005,
                    )
                np.testing.assert_allclose(
                    [float(value) for value in roles[f"joined-{name}"].text.split(",")],
                    results[head, query], atol=0.005,
                )


    def test_knob_animation_scales_every_bar_together_or_per_slice(self):
        value = torch.tensor([10.0, 8.0, 9.0, 7.0, 1.0, 2.0, 1.0, 1.0])

        def frames_for(knob_sets):
            with patch.object(slices, "display") as output:
                slices.show_knobs(value, knob_sets, "cat's value vector")
            bundle = output.call_args.args[0]
            match = re.search(r'<script type="application/json" data-frames>(.*?)</script>',
                              bundle["text/html"], re.S)
            frames = json.loads(match.group(1))
            self.assertEqual(bundle["image/svg+xml"], frames[-1])
            return frames

        def roles(frame):
            return {node.get("data-role"): node for node in ET.fromstring(frame).iter()
                    if node.get("data-role")}

        one_knob = [(0.1,), (0.2328,), (0.5,), (0.9,)]
        for knobs, frame in zip(one_knob, frames_for(one_knob)):
            nodes = roles(frame)
            for index in range(8):
                self.assertAlmostEqual(float(nodes[f"bar-{index}"].get("data-height"))
                                       / float(nodes[f"bar-{index}"].get("data-full")),
                                       knobs[0], places=2)
                self.assertEqual(nodes[f"bar-text-{index}"].text,
                                 f"{value[index].item() * knobs[0]:.2f}")
            self.assertEqual(nodes["knob-text-0"].text, f"{knobs[0]:.3f}")

        two_knobs = [(0.9, 0.1), (0.1, 0.9)]
        for knobs, frame in zip(two_knobs, frames_for(two_knobs)):
            nodes = roles(frame)
            for index in range(8):
                ratio = (float(nodes[f"bar-{index}"].get("data-height"))
                         / float(nodes[f"bar-{index}"].get("data-full")))
                self.assertAlmostEqual(ratio, knobs[index // 4], places=2)
            self.assertEqual(nodes["knob-text-0"].text, f"{knobs[0]:.3f}")
            self.assertEqual(nodes["knob-text-1"].text, f"{knobs[1]:.3f}")
        with self.assertRaises(ValueError):
            slices.show_knobs(value, [(0.1, 0.2, 0.3)], "uneven")


class ScoreFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lesson = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "make_score_figures", lesson / "scripts" / "make_score_figures.py")
        cls.figures = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.figures)
        notebook = json.loads((lesson / "01-attention-and-position.ipynb").read_text(encoding="utf-8"))
        cls.sources = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]
                       if cell.get("id") in {"heads-score-products", "heads-value-contribution"}}
        cls.markdown = "\n".join("".join(cell["source"]) for cell in notebook["cells"]
                                 if cell["cell_type"] == "markdown")

    def test_figures_draw_without_overlaps_and_notebook_links_them(self):
        with tempfile.TemporaryDirectory() as folder:
            written = self.figures.main(Path(folder))
            self.assertEqual(len(written), 3)
            for path in written:
                self.assertGreater(path.stat().st_size, 10_000)
                self.assertIn(f"images/{path.name})", self.markdown)

    def test_shape_figure_names_the_shapes_the_attention_operations_produce(self):
        rows = torch.zeros(2, 6, 16)
        cut = rows.view(2, 6, 4, 4).transpose(1, 2)
        scores = cut @ cut.transpose(-2, -1)
        blended = torch.softmax(scores, dim=-1) @ cut
        glued = blended.transpose(1, 2).contiguous().view(2, 6, 16)
        shapes = [tuple(tensor.shape) for tensor in (rows, cut, scores, blended, glued)]
        with tempfile.TemporaryDirectory() as folder, patch.object(self.figures.Canvas, "save", autospec=True) as save:
            self.figures.attention_shapes(Path(folder))
        labels = {text.get_text() for text in save.call_args.args[0].texts}
        plt.close(save.call_args.args[0].figure)
        for shape in shapes:
            self.assertIn(str(shape), labels)

    def test_current_block_images_resolve_in_main_and_focused_lessons(self):
        lesson = Path(__file__).resolve().parents[1]
        for path in [lesson / "02-complete-transformer-block.ipynb",
                     lesson / "focused" / "02-transformer-block-focused.ipynb"]:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            text = "\n".join("".join(cell["source"]) for cell in notebook["cells"]
                             if cell["cell_type"] == "markdown")
            links = re.findall(r"!\[[^\n]*\]\(([^)]+)\)", text)
            self.assertTrue(links, path.name)
            for link in links:
                with self.subTest(notebook=path.name, image=link):
                    self.assertNotIn("\\", link)
                    self.assertTrue((path.parent / Path(*link.split("/"))).is_file(), link)

    def test_shape_diagram_draws_exact_feature_and_score_grid_counts(self):
        grids = {}
        colors = {}
        save = self.figures.Canvas.save

        def check_grids(canvas, path):
            for artist in canvas.axes.patches:
                identifier = artist.get_gid()
                if identifier is not None:
                    name, row, column = identifier.split(":")
                    position = (int(row), int(column))
                    grids.setdefault(name, []).append(position)
                    colors.setdefault(name, {})[position] = tuple(artist.get_facecolor())
            save(canvas, path)

        with tempfile.TemporaryDirectory() as folder, patch.object(self.figures.Canvas, "save", check_grids):
            self.figures.attention_shapes(Path(folder))

        expected = {}
        for batch in range(2):
            expected.update({f"input-{batch}": (6, 16), f"output-{batch}": (6, 16)})
            for head in range(4):
                expected.update({f"regroup-{batch}-{head}": (6, 4),
                                 f"score-{batch}-{head}": (6, 6), f"blend-{batch}-{head}": (6, 4)})
        self.assertEqual(set(grids), set(expected))
        for name, (rows, columns) in expected.items():
            with self.subTest(grid=name):
                self.assertEqual(len(grids[name]), rows * columns)
                self.assertEqual(set(grids[name]), {(row, column) for row in range(rows) for column in range(columns)})
        identities = set()
        for batch in range(2):
            for head in range(4):
                color = colors[f"regroup-{batch}-{head}"][(0, 0)]
                identities.add(color)
                for stage in ("regroup", "score", "blend"):
                    self.assertEqual(set(colors[f"{stage}-{batch}-{head}"].values()), {color})
                for stage in ("input", "output"):
                    for row in range(6):
                        for column in range(head * 4, (head + 1) * 4):
                            self.assertEqual(colors[f"{stage}-{batch}"][(row, column)], color)
        self.assertEqual(len(identities), 8)

    def test_figure_numbers_equal_the_numbers_the_notebook_computes(self):
        state = {"torch": torch, "math": math, "walkthrough": walkthrough,
                 "TOKENS": self.figures.TOKENS}
        with redirect_stdout(io.StringIO()):
            for name in ["heads-score-products", "heads-value-contribution"]:
                exec(self.sources[name], state)
        torch.testing.assert_close(state["sat_question"].double(),
                                   torch.tensor(self.figures.QUESTION, dtype=torch.float64))
        torch.testing.assert_close(state["cat_key"].double(),
                                   torch.tensor(self.figures.KEY, dtype=torch.float64))
        torch.testing.assert_close(walkthrough.SAT_RAW_SCORES,
                                   torch.tensor(self.figures.SAT_RAW_SCORES, dtype=torch.float64))
        torch.testing.assert_close(walkthrough.CAT_VALUE,
                                   torch.tensor(self.figures.VALUE, dtype=torch.float64))


class ScoreScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads((Path(__file__).resolve().parents[1]
                               / "01-attention-and-position.ipynb").read_text(encoding="utf-8"))
        cls.cells = {cell.get("id"): "".join(cell["source"]) for cell in notebook["cells"]}
        cls.markdown = "\n".join(text for cell, text in
                                 ((c, "".join(c["source"])) for c in notebook["cells"])
                                 if cell["cell_type"] == "markdown")

    @staticmethod
    def frames_from(display_mock):
        bundle = display_mock.call_args.args[0]
        match = re.search(r'<script type="application/json" data-frames>(.*?)</script>',
                          bundle["text/html"], re.S)
        frames = json.loads(match.group(1))
        assert bundle["image/svg+xml"] == frames[-1]
        return frames

    @staticmethod
    def roles(frame):
        return {node.get("data-role"): node for node in ET.fromstring(frame).iter()
                if node.get("data-role")}

    def test_stretched_cat_scores_match_the_numbers_quoted_in_the_lesson(self):
        state = {"torch": torch, "math": math, "np": np}
        with redirect_stdout(io.StringIO()):
            for name in ["9d9bfffd", "p1-familiar-sentence-code", "5ec7ec88"]:
                exec(self.cells[name], state)
        tokens = state["TOKENS"]
        with patch.object(scaling, "display") as output:
            scaling.show_stretched_scores(tokens, state["cat_scores"], [1, 2, 4, 8])
        frames = self.frames_from(output)
        self.assertEqual(len(frames), 4)
        first, last = self.roles(frames[0]), self.roles(frames[-1])
        cat, mat = tokens.index("cat"), tokens.index("mat")
        self.assertEqual(first[f"weight-{cat}"].text, "0.354")
        self.assertEqual(first[f"weight-{mat}"].text, "0.230")
        self.assertEqual(first["room"].text, "room to move: 0.777")
        self.assertEqual(last[f"weight-{cat}"].text, "0.968")
        self.assertEqual(last[f"weight-{mat}"].text, "0.031")
        self.assertEqual(last["room"].text, "room to move: 0.061")
        for needle in ["0.354", "0.230", "0.968", "0.031", "0.777", "0.061"]:
            self.assertIn(needle, self.markdown)

    def test_width_animation_shows_why_only_the_square_root_keeps_attention_steady(self):
        with patch.object(scaling, "display") as output:
            result = scaling.show_width_effects([4, 16, 64, 256], seed=11)
        frames = self.frames_from(output)
        self.assertEqual(len(frames), 4)
        self.assertEqual([round(size, 1) for size in result["typical"]], [1.9, 4.1, 7.9, 15.5])
        top = result["top"]
        self.assertEqual([round(top["no scaling"][i], 3) for i in (0, 3)], [0.471, 0.930])
        steady = top["divide by sqrt(width)"]
        self.assertTrue(0.277 <= min(steady) and max(steady) <= 0.293 + 5e-4)
        self.assertEqual([round(top["divide by width"][i], 3) for i in (0, 3)], [0.168, 0.092])
        for index, frame in enumerate(frames):
            nodes = self.roles(frame)
            for row, option in enumerate(scaling.OPTIONS):
                self.assertEqual(nodes[f"bar-{row}"].get("data-top"), f"{top[option][index]:.4f}")
                self.assertEqual(nodes[f"top-{row}"].text, f"top weight {top[option][index]:.3f}")

    def test_stretch_animation_needs_a_stretch(self):
        with self.assertRaises(ValueError):
            scaling.show_stretched_scores(["cat"], torch.tensor([1.0]), [])


class ShortTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cells = lesson_cells()
        cls.cells = cells
        cls.state = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "math": math, "SEED": 23,
                     }
        corpus = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
        corpus.write("The cat sat on the mat and looked at the dog. " * 120)  # a stand-in for the downloaded book
        corpus.close()
        cls.addClassCleanup(Path(corpus.name).unlink)
        cls.state["CORPUS_FILE"] = Path(corpus.name)
        with redirect_stdout(io.StringIO()):
            try:  # the pretrained tokenizer is downloaded once, so offline machines without a cache skip
                for name in ["data-tokenize", "data-pairs", "data-build"]:
                    exec(cells[name], cls.state)
                cls.data_error = None
            except Exception as error:
                cls.data_error = error
                exec("from torch.utils.data import Dataset, DataLoader", cls.state)
                cls.state.update(PAD_ID=0, BOS_ID=0, LABEL_PAD_ID=-100, vocab_size=32100,
                                 train_pairs=[([1, 2], [0, 3, 4])] * 40)
            for name in ["data-dataset", "data-collate", "data-loader", "short-block", "short-ffn", "short-encoder-layer", "short-decoder-layer", "short-model"]:
                exec(cells[name], cls.state)

    def need_data(self):
        if self.data_error is not None:
            self.skipTest(f"needs the T5 tokenizer (download or cache): {self.data_error!r}")

    def test_gutenberg_licence_text_is_cut_off_and_whitespace_squeezed(self):
        raw = "licence\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nAlice  was\n[Illustration]\nbeginning.\n*** END OF THIS PROJECT GUTENBERG EBOOK X ***\nmore licence"
        self.assertEqual(corpus.strip_gutenberg(raw), "Alice was beginning.")
        self.assertEqual(corpus.strip_gutenberg("no  markers\nhere"), "no markers here")  # missing markers: keep everything

    def test_corpus_is_downloaded_only_when_the_file_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "corpus.txt"

            def fake_download(url, target):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("hello", encoding="utf-8")

            with patch.object(corpus, "download_text", side_effect=fake_download) as download:
                self.assertEqual(corpus.ensure_corpus("https://example.invalid/book.txt", path), path)
                corpus.ensure_corpus("https://example.invalid/book.txt", path)
            download.assert_called_once()
        self.assertEqual(corpus.CORPUS_FILE.parent.name, "data")  # the git-ignored data/ folder

    def test_sliding_window_makes_overlapping_source_target_pairs(self):
        self.need_data()
        state = self.state
        ids = list(range(100, 200))
        pairs = state["make_pairs"](ids, 32, 32, 16)
        source, target = pairs[0]
        self.assertEqual(source, ids[0:32])
        self.assertEqual(target, [state["BOS_ID"]] + ids[32:64])
        self.assertEqual(pairs[1][0], ids[16:48])                      # the window moved 16 tokens
        self.assertEqual(len(pairs), (100 - 64) // 16 + 1)              # the last window still fits
        self.assertEqual(pairs[-1][1][-1], ids[2 * 16 + 63])
        self.assertEqual(state["make_pairs"](ids[:63], 32, 32, 16), [])         # too short for even one window
        self.assertEqual(state["vocab_size"], 32100)

    def test_book_is_split_before_windowing_so_no_window_crosses_the_split(self):
        self.need_data()
        state = self.state
        split = len(state["train_ids"])
        self.assertEqual(state["train_ids"] + state["val_ids"], state["corpus_ids"])
        self.assertLessEqual(len(state["train_ids"]), 0.9 * len(state["corpus_ids"]) + 1)
        every_train_token = {t for source, target in state["train_pairs"] for t in source + target[1:]}
        self.assertTrue(every_train_token <= set(state["train_ids"]))
        self.assertGreater(split, 0)

    def test_make_pairs_demo_shows_overlap_and_drops_the_partial_tail(self):
        self.need_data()
        pairs = self.state["make_pairs"](list(range(1, 13)), 4, 3, 3)
        self.assertEqual(pairs, [([1, 2, 3, 4], [0, 5, 6, 7]), ([4, 5, 6, 7], [0, 8, 9, 10])])  # numbers 11 and 12 fit no window

    def run_ready_made_cells(self, *names):
        state = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "math": math, "SEED": 23}
        output = io.StringIO()
        fake_articles = [f"Place{i} is an unincorporated community in County{i % 7}, in the U.S. state of Ohio. " * 4
                         for i in range(40)]
        with patch.object(corpus, "ensure_corpus", return_value=self.state["CORPUS_FILE"]), \
                patch.object(corpus, "ensure_wikipedia_places", side_effect=lambda: list(fake_articles)), \
                redirect_stdout(output):
            for name in names:
                exec(self.cells[name], state)
        state["fake_articles"] = fake_articles
        return state, output.getvalue()

    def test_ready_made_blocks_equal_hand_built_pairs_with_no_overlap(self):
        self.need_data()
        state, _ = self.run_ready_made_cells("short-data", "short-block", "short-ffn", "short-encoder-layer", "short-decoder-layer", "short-model", "short-run")
        for ids, examples in [(state["train_ids"], state["train_examples"]),
                              (state["val_ids"], state["val_examples"])]:
            built = self.state["make_pairs"](ids, 32, 32, 64)  # a step as wide as the window means no overlap
            self.assertEqual([e["input_ids"] for e in examples], [pair[0] for pair in built])
            self.assertEqual([e["labels"] for e in examples], [pair[1][1:] for pair in built])
        self.assertEqual(len(state["train_examples"]), len(state["train_ids"]) // 64)
        batch = state["collate"](state["val_examples"][:4])
        built = self.state["make_pairs"](state["val_ids"], 32, 32, 64)[:4]
        self.assertEqual(batch["decoder_input_ids"].tolist(), [pair[1][:-1] for pair in built])
        self.assertEqual(tuple(next(iter(state["loader"]))["input_ids"].shape), (min(32, len(state["train_examples"])), 32))

    def test_writing_demo_holds_back_whole_articles_before_tokenizing(self):
        self.need_data()
        state, _ = self.run_ready_made_cells("short-data")
        train, held_back = state["train_articles"], state["val_articles"]
        self.assertTrue(train)
        self.assertTrue(held_back)
        self.assertTrue(set(train).isdisjoint(held_back))
        self.assertEqual(sorted(train + held_back), sorted(state["fake_articles"]))
        for articles, token_ids in [(train, state["train_ids"]), (held_back, state["val_ids"])]:
            expected = state["tokenizer"](
                " ".join(articles), add_special_tokens=False, verbose=False
            )["input_ids"]
            self.assertEqual(token_ids, expected)

    def test_wikipedia_places_are_downloaded_once_and_stubs_are_skipped(self):
        one = {"query": {"categorymembers": [{"title": "Alpha"}, {"title": "Beta"}]}}
        two = {"query": {"categorymembers": [{"title": "Alpha"}]}}  # a title in two categories is asked for once
        intros = {"query": {"pages": [
            {"title": "Alpha", "extract": "Alpha is an unincorporated community in Ohio.\n\nIt has one road and a church."},
            {"title": "Beta", "extract": "Beta."},
        ]}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "places.json"
            with patch.object(corpus, "_wikipedia", side_effect=[one, two, intros]) as api, \
                    patch.object(corpus.time, "sleep"):
                corpus.download_wikipedia_places(path, categories=["One", "Two"])
            self.assertEqual(api.call_args_list[2].kwargs["titles"], "Alpha|Beta")
            with patch.object(corpus, "_wikipedia", side_effect=AssertionError("must read the saved file")):
                texts = corpus.ensure_wikipedia_places(path)
        self.assertEqual(texts, ["Alpha is an unincorporated community in Ohio. It has one road and a church."])  # the stub is skipped
        self.assertEqual(corpus.PLACES_FILE.parent.name, "data")  # the git-ignored data/ folder

    def test_collator_padding_is_hidden_from_the_model_and_the_loss(self):
        self.need_data()
        state, _ = self.run_ready_made_cells("short-data", "short-block", "short-ffn", "short-encoder-layer", "short-decoder-layer", "short-model", "short-run")
        model, collate, scores_for = state["model"], state["collate"], state["scores_for"]
        long, short = ({"input_ids": [3, 4, 5, 8, 9], "labels": [6, 7, 2, 1]},
                       {"input_ids": [3, 4, 5], "labels": [6, 7]})
        together, alone = collate([long, short]), collate([short])
        self.assertEqual(together["labels"][1].tolist(), [6, 7, state["PAD_ID"], state["PAD_ID"]])  # padded answers hold the pad token, which the loss skips
        self.assertEqual(together["attention_mask"][1].tolist(), [1, 1, 1, 0, 0])
        self.assertEqual(together["decoder_input_ids"][1].tolist(), [state["BOS_ID"], 6, 7, state["BOS_ID"]])
        with torch.no_grad():
            torch.testing.assert_close(scores_for(model, together)[1, :2], scores_for(model, alone)[0],
                                       atol=1e-5, rtol=1e-4)

    def test_the_run_cell_starts_from_the_loss_of_a_model_that_knows_nothing(self):
        self.need_data()
        _, output = self.run_ready_made_cells("short-data", "short-block", "short-ffn", "short-encoder-layer", "short-decoder-layer", "short-model", "short-run")
        self.assertIn("32, 32100)", output)  # one score for every vocabulary token at every decoder position
        self.assertTrue(10.0 < float(output.split("loss: ")[1].split()[0]) < 11.0)  # near ln(32100), equal chances for every token

    def test_dataset_shifts_the_target_one_place(self):
        data = self.state["EncoderDecoderDataset"]([([5, 6], [0, 7, 8, 1])])
        item = data[0]
        self.assertEqual(item["src_ids"].tolist(), [5, 6])
        self.assertEqual(item["tgt_input"].tolist(), [0, 7, 8])
        self.assertEqual(item["tgt_label"].tolist(), [7, 8, 1])

    def test_collate_pads_to_the_widest_pair_and_builds_both_masks(self):
        state = self.state
        loader = state["build_dataloader"]([([5, 6], [0, 7, 8, 1]), ([9, 10, 11, 12], [0, 13, 1])],
                                           batch_size=2, shuffle=False)
        batch = next(iter(loader))
        pad, ignore = state["PAD_ID"], state["LABEL_PAD_ID"]
        self.assertEqual(batch["src_ids"].tolist(), [[5, 6, pad, pad], [9, 10, 11, 12]])
        self.assertEqual(batch["tgt_input"].tolist(), [[0, 7, 8], [0, 13, pad]])
        self.assertEqual(batch["tgt_label"].tolist(), [[7, 8, 1], [13, 1, ignore]])
        self.assertEqual(tuple(batch["src_mask"].shape), (2, 1, 1, 4))
        self.assertEqual(batch["src_mask"][0, 0, 0].tolist(), [True, True, False, False])
        self.assertEqual(tuple(batch["tgt_mask"].shape), (2, 1, 3, 3))
        self.assertEqual(batch["tgt_mask"][0, 0].tolist(), [[True, False, False], [True, True, False], [True, True, True]])
        self.assertEqual(batch["tgt_mask"][1, 0, 2].tolist(), [True, True, False])  # causal, and the pad key is hidden

    def test_window_batches_are_rectangles_that_need_no_padding(self):
        self.need_data()
        batch = self.state["batch"]
        self.assertEqual(batch["src_ids"].shape[0], 32)
        self.assertEqual(tuple(batch["tgt_mask"].shape), (32, 1, 32, 32))  # every window is the same length
        self.assertFalse((batch["tgt_label"] == self.state["LABEL_PAD_ID"]).any())  # equal lengths: nothing to pad
        self.assertTrue(batch["src_mask"].all())

    def test_padding_does_not_change_what_the_model_says_about_real_tokens(self):
        torch.manual_seed(6)
        model = self.state["EncoderDecoderTransformerLM"](12)
        model.eval()
        data = self.state["EncoderDecoderDataset"]([([3, 4, 5], [0, 6, 7, 1]), ([3, 4, 5, 8, 9], [0, 6, 7, 2, 1])])
        collate = self.state["collate_fn"]
        together, alone = collate([data[0], data[1]]), collate([data[0]])
        run = lambda b: model(b["src_ids"], b["tgt_input"], b["src_mask"], b["tgt_mask"])
        torch.testing.assert_close(run(together)[0, :3], run(alone)[0], atol=1e-5, rtol=1e-4)

    def test_rope_keeps_lengths_and_makes_scores_depend_on_the_gap(self):
        rotate = self.state["RoPEAttention"](32, 4).rope
        torch.manual_seed(5)
        x = torch.randn(2, 6, 3, 8)
        torch.testing.assert_close(rotate(x).norm(dim=-1), x.norm(dim=-1))
        query = torch.randn(1, 1, 1, 8).expand(1, 12, 1, 8)
        key = torch.randn(1, 1, 1, 8).expand(1, 12, 1, 8)
        turned_q, turned_k = rotate(query), rotate(key)
        score = lambda i, j: (turned_q[0, i, 0] @ turned_k[0, j, 0]).item()
        self.assertAlmostEqual(score(2, 7), score(5, 10), places=4)
        self.assertGreater(abs(score(2, 7) - score(2, 8)), 1e-4)

    def test_self_attention_is_causal_and_cross_attention_reads_a_longer_source(self):
        torch.manual_seed(1)
        attention = self.state["RoPEAttention"](32, 4)
        x = torch.randn(2, 7, 32)
        changed = x.clone()
        changed[:, 4:] += 1.0
        torch.testing.assert_close(attention(x, is_causal=True)[:, :4], attention(changed, is_causal=True)[:, :4],
                                   atol=1e-6, rtol=1e-5)
        self.assertFalse(torch.allclose(attention(x)[:, :4], attention(changed)[:, :4]))  # no mask: they do see ahead
        output = attention(torch.randn(2, 7, 32), kv_input=torch.randn(2, 9, 32))
        self.assertEqual(tuple(output.shape), (2, 7, 32))  # the query's length, not the source's

    def test_decoder_can_read_a_source_of_a_different_length(self):
        torch.manual_seed(1)
        model = self.state["EncoderDecoderTransformerLM"](12)
        scores = model(torch.randint(0, 12, (2, 11)), torch.randint(0, 12, (2, 7)))
        self.assertEqual(tuple(scores.shape), (2, 7, 12))  # the decoder's length, not the source's

    def test_decoder_hides_future_words_and_reads_the_source(self):
        torch.manual_seed(3)
        model = self.state["EncoderDecoderTransformerLM"](12)
        model.eval()
        sources = torch.randint(0, 12, (4, 8))
        decoder_inputs = torch.randint(0, 12, (4, 7))
        scores = model(sources, decoder_inputs)
        self.assertEqual(tuple(scores.shape), (4, 7, 12))
        changed = decoder_inputs.clone()
        changed[:, 3] = (changed[:, 3] + 1) % 12
        torch.testing.assert_close(scores[:, :3], model(sources, changed)[:, :3], atol=1e-6, rtol=1e-5)
        self.assertFalse(torch.allclose(scores[:, 3:], model(sources, changed)[:, 3:]))
        other_sources = sources.clone()
        other_sources[:, 2] = (other_sources[:, 2] + 1) % 12
        self.assertFalse(torch.allclose(scores, model(other_sources, decoder_inputs)))

    def test_encoder_reads_in_both_directions(self):
        torch.manual_seed(4)
        model = self.state["EncoderDecoderTransformerLM"](12)
        sources = torch.randint(0, 12, (3, 8))
        changed = sources.clone()
        changed[:, 7] = (changed[:, 7] + 1) % 12
        self.assertFalse(torch.allclose(model.encode(sources)[:, 0], model.encode(changed)[:, 0]))


class AttentionLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lesson = Path(__file__).resolve().parents[1]
        notebook = json.loads((lesson / "02-complete-transformer-block.ipynb").read_text(encoding="utf-8"))
        cls.cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        spec = importlib.util.spec_from_file_location("make_part2_figures", lesson / "scripts" / "make_part2_figures.py")
        cls.figures = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.figures)

    def run_layout(self, heads):
        state = {"torch": torch, "math": math, "D_MODEL": 16, "NUM_HEADS": heads,
                 "TOKENS": ["the", "cat", "sat", "on", "the", "mat"]}
        with redirect_stdout(io.StringIO()):
            exec(self.cells["layout-labelled-rows-compute"], state)
        state.update({f"layout_{name}": value for name, value in self.figures.score_word_pairs(state).items()})
        return state

    def test_word_pair_tables_match_independent_feature_by_feature_scores(self):
        for heads in (2, 4):
            with self.subTest(heads=heads):
                state = self.run_layout(heads)
                rows, width = state["layout_rows"][0], 16 // heads
                expected = []
                for head in range(heads):
                    head_scores = []
                    for asking in range(6):
                        scores = []
                        for source in range(6):
                            score = sum(
                                float(rows[asking, head * width + feature]) / 100
                                * float(rows[5 - source, head * width + feature]) / 100
                                for feature in range(width)
                            )
                            scores.append(score)
                        head_scores.append(scores)
                    expected.append(head_scores)
                torch.testing.assert_close(state["layout_scores"], torch.tensor([expected]), atol=1e-6, rtol=1e-5)
                self.assertEqual(tuple(state["layout_wrong"].shape), (1, 6, heads, heads))

    def test_join_keeps_every_word_and_each_heads_complete_slice(self):
        for heads in (2, 4):
            with self.subTest(heads=heads):
                state = self.run_layout(heads)
                width = 16 // heads
                for word in range(6):
                    for head in range(heads):
                        torch.testing.assert_close(
                            state["layout_joined"][0, word, head * width:(head + 1) * width],
                            state["layout_blended"][0, head, word],
                        )


class PredictionWalkthroughTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = LESSON / "02-complete-transformer-block.ipynb"
        cls.cells = lesson_cells()
        cls.state = {"__vsc_ipynb_file__": str(path)}
        with redirect_stdout(io.StringIO()), patch.object(plt, "show", side_effect=lambda: plt.close(plt.gcf())):
            for name in [
                "fecd2672", "0850d7a5", "b38fafc9", "f81edb6b",
                "prediction-questions-compute", "451f210b", "prediction-scores-compute",
                "prediction-loss-compute", "prediction-feedback-compute",
            ]:
                exec(cls.cells[name], cls.state)

    def test_loss_grades_the_actual_next_words_and_the_control_changes_only_one_question(self):
        state = self.state
        scores = state["word_scores"].detach()
        answers = torch.tensor([state["VOCAB"][word] for word in state["TOKENS"]])
        correct_probabilities = torch.softmax(scores, dim=-1)[torch.arange(len(answers)), answers]
        torch.testing.assert_close(state["per_question_loss"].detach(), -correct_probabilities.log())
        torch.testing.assert_close(state["loss"].detach(), -correct_probabilities.log().mean())
        torch.testing.assert_close(state["improved_losses"][:-1], state["per_question_loss"].detach()[:-1])
        self.assertLess(state["improved_losses"][-1].item(), state["per_question_loss"][-1].item())
        torch.testing.assert_close(state["prediction_head"].weight.detach(), state["head_before_feedback"])

    def test_forward_walkthrough_cannot_read_a_later_input_word(self):
        changed = dict(self.state)
        changed["input_ids"] = self.state["input_ids"].clone()
        changed["input_ids"][0, -1] = self.state["VOCAB"]["mat"]
        with redirect_stdout(io.StringIO()):
            exec(self.cells["451f210b"], changed)
        original_scores = self.state["word_scores"].detach()
        changed_scores = changed["word_scores"].detach()
        torch.testing.assert_close(original_scores[:-1], changed_scores[:-1])
        self.assertFalse(torch.allclose(original_scores[-1], changed_scores[-1]))


class ClassificationReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = LESSON / "02-complete-transformer-block.ipynb"
        cells = lesson_cells()
        cls.state = {"__vsc_ipynb_file__": str(path)}
        with redirect_stdout(io.StringIO()), patch.object(plt, "show", side_effect=lambda: plt.close(plt.gcf())):
            for name in ["fecd2672", "0850d7a5", "b38fafc9", "f81edb6b"]:
                exec(cells[name], cls.state)
        cls.random_before = torch.get_rng_state().clone()
        with redirect_stdout(io.StringIO()):
            for name in [
                "headline-examples-compute", "classification-readout-compute",
                "headline-scores-compute", "headline-loss-compute",
            ]:
                exec(cells[name], cls.state)
            cls.state["headline_rows"].retain_grad()
            cls.state["headline_summary"].retain_grad()
            for name in ["headline-feedback-compute"]:
                exec(cells[name], cls.state)
        cls.random_after = torch.get_rng_state().clone()

    def test_readout_detours_do_not_change_later_random_initialization(self):
        self.assertTrue(torch.equal(self.random_before, self.random_after))

    def test_headline_loss_matches_the_correct_category_probability(self):
        state = self.state
        scores = state["headline_scores"].detach()
        targets = torch.tensor([state["category_names"].index(label) for _, label in state["headline_examples"]])
        probabilities = torch.softmax(scores, dim=-1)
        expected = -probabilities[torch.arange(len(targets)), targets].log()
        torch.testing.assert_close(state["headline_probabilities"].detach(), probabilities)
        torch.testing.assert_close(state["headline_losses"].detach(), expected)
        torch.testing.assert_close(state["headline_loss"].detach(), expected.mean())

    def test_pooling_feedback_reaches_every_encoder_row_and_trainable_part(self):
        state = self.state
        rows, summary = state["headline_rows"], state["headline_summary"]
        self.assertIsNotNone(rows.grad)
        self.assertIsNotNone(summary.grad)
        expected = summary.grad.unsqueeze(1).expand_as(rows) / rows.shape[1]
        torch.testing.assert_close(rows.grad, expected)
        for parameter in state["headline_parameters"].values():
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.norm().item(), 0)
        torch.testing.assert_close(state["headline_classifier"].weight.detach(), state["headline_head_before"])

    def test_illustration_values_match_the_default_untrained_headline_example(self):
        lesson = Path(__file__).resolve().parents[1]
        entry, = json.loads((lesson / "images" / "03-headline-classification-prompts.json")
                            .read_text(encoding="utf-8"))
        values = entry["measured_example"]
        state = self.state
        self.assertEqual(values["headline"], state["headline_examples"][0][0])
        self.assertEqual(values["labels"], state["category_names"])
        self.assertTrue((lesson / "images" / entry["filename"]).is_file())
        for field, measured in [
            ("raw_scores", state["headline_scores"][0].detach()),
            ("probabilities", state["headline_probabilities"][0].detach()),
            ("first_feature_values", state["headline_rows"][0, :, 0].detach()),
        ]:
            torch.testing.assert_close(torch.tensor(values[field]), measured)
        self.assertAlmostEqual(values["first_loss"], state["headline_losses"][0].item(), places=5)
        self.assertAlmostEqual(values["first_feature_mean"], state["headline_summary"][0, 0].item(), places=5)


class InitializationExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "02-complete-transformer-block.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        cls.state = {"__vsc_ipynb_file__": str(path)}
        with redirect_stdout(io.StringIO()):
            exec(cells["fecd2672"], cls.state)
            cls.random_before = torch.get_rng_state().clone()
            exec(cells["init-where-code"], cls.state)
            cls.random_after = torch.get_rng_state().clone()

    def test_example_leaves_later_random_numbers_unchanged(self):
        self.assertTrue(torch.equal(self.random_before, self.random_after))

    def test_every_linear_layer_gets_xavier_spread_and_zero_biases(self):
        ffn = self.state["start_ffn"]
        for layer in (ffn.expand, ffn.project):
            fan_out, fan_in = layer.weight.shape
            expected = (2 / (fan_in + fan_out)) ** 0.5
            self.assertAlmostEqual(layer.weight.std().item() / expected, 1.0, delta=0.08)
            self.assertTrue(bool((layer.bias == 0).all()))

    def test_no_two_hidden_units_start_as_twins(self):
        weights = self.state["start_ffn"].expand.weight
        self.assertEqual(torch.unique(weights, dim=0).shape[0], weights.shape[0])


class PartTwoFigureScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lesson = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "make_part2_figures", cls.lesson / "scripts" / "make_part2_figures.py")
        cls.figures = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.figures)
        cls.notebook = json.loads((cls.lesson / "02-complete-transformer-block.ipynb").read_text(encoding="utf-8"))

    def test_notebook_code_cells_only_contain_learning_code(self):
        drawing = re.compile(r"\bplt\.|\bsns\.|matplotlib|seaborn|FuncAnimation|\.imshow\(|\.heatmap\(")
        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                with self.subTest(cell=cell["id"]):
                    self.assertIsNone(drawing.search("".join(cell["source"])))

    def test_quick_figures_are_drawn_from_the_notebooks_own_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            written = self.figures.main(Path(folder))
            self.assertEqual([path.name for path in written], self.figures.FIGURE_FILENAMES[:-1])
            for path in written:
                self.assertGreater(path.stat().st_size, 10_000)

    def test_every_figure_is_committed_and_shown_in_the_notebook(self):
        markdown = "\n".join(lesson_cells(kind="markdown").values())
        for name in self.figures.FIGURE_FILENAMES:
            with self.subTest(figure=name):
                self.assertIn(f"images/{name})", markdown)
                self.assertTrue((self.lesson / "images" / name).is_file())

    def test_dropout_chart_does_not_clip_low_or_high_losses(self):
        state = {"CURVE_EPOCHS": 3, "curves": {0.0: [8.0, 2.0, 0.3], 0.1: [8.1, 2.4, 0.5]}}
        with patch.object(self.figures, "save") as save:
            self.figures.dropout_held_back_loss(state, self.lesson / "images")
        figure = save.call_args.args[0]
        self.addCleanup(plt.close, figure)
        low, high = figure.axes[0].get_ylim()
        self.assertLess(low, 0.3)
        self.assertGreater(high, 8.1)


class EncoderDecoderCrossAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = LESSON / "02-complete-transformer-block.ipynb"
        cells = lesson_cells()
        cls.state = {"__vsc_ipynb_file__": str(path)}
        with redirect_stdout(io.StringIO()):
            for name in ["fecd2672", "0850d7a5", "b38fafc9", "f81edb6b", "encdec-compute"]:
                exec(cells[name], cls.state)

    def test_writer_rows_ask_every_source_note_in_one_weight_row_each(self):
        weights = self.state["cross_weights"].detach()
        self.assertEqual(tuple(weights.shape), (1, 3, 3))
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(1, 3))

    def test_cross_attention_keeps_every_source_row_and_matches_a_hand_blend(self):
        state = self.state
        self.assertEqual(tuple(state["notes"].shape), (1, 3, 16))
        expected = state["cross_weights"][0, 1] @ state["deliver"](state["notes"])[0]
        torch.testing.assert_close(state["source_clues"][0, 1], expected)


class RopeFigureScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lesson = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "make_rope_figures", cls.lesson / "scripts" / "make_rope_figures.py")
        cls.rope = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.rope)
        cls.notebook = json.loads((cls.lesson / "02-complete-transformer-block.ipynb").read_text(encoding="utf-8"))

    def test_torchtune_rope_keeps_length_and_turns_scores_by_the_gap_only(self):
        self.rope.check_what_the_figures_claim()

    def test_figures_draw(self):
        with tempfile.TemporaryDirectory() as folder:
            written = self.rope.main(Path(folder))
            self.assertEqual([path.name for path in written], self.rope.FIGURE_FILENAMES)
            for path in written:
                self.assertGreater(path.stat().st_size, 10_000)

    def test_every_rope_figure_is_committed_and_shown_in_the_notebook(self):
        markdown = "\n".join("".join(cell["source"]) for cell in self.notebook["cells"]
                             if cell["cell_type"] == "markdown")
        for name in self.rope.FIGURE_FILENAMES:
            with self.subTest(figure=name):
                self.assertIn(f"images/{name})", markdown)
                self.assertTrue((self.lesson / "images" / name).is_file())

    def test_sections_one_to_six_use_plain_word_rows(self):
        setup = next("".join(cell["source"]) for cell in self.notebook["cells"] if cell["id"] == "fecd2672")
        self.assertNotIn("sinusoidal", setup)
        self.assertIn("x_demo = demo_embedding(TOKEN_IDS)", setup)


class EncoderOnlyMaskedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lesson = Path(__file__).resolve().parents[1]
        notebook = json.loads((lesson / "03-encoder-only-masked-language-model.ipynb").read_text(encoding="utf-8"))
        cls.cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}
        cls.markdown = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown")
        cls.lesson = lesson

    def load_data_cell(self):
        census = ("{0} is a census-designated place (CDP) in Harris County, Texas, United States. "
                  "The population was {1} at the 2020 census.")
        community = "{0} is an unincorporated community in Pike County, in the U.S. state of Ohio. It has one church."
        fake = [census.format(f"Town{i}", 100 + i) if i % 2 else community.format(f"Town{i}") for i in range(40)]
        import random
        from collections import Counter
        state = {"torch": torch, "random": random, "re": re, "Counter": Counter, "SEED": 23}
        with patch.object(corpus, "ensure_wikipedia_places", side_effect=lambda: list(fake)), \
                redirect_stdout(io.StringIO()):
            exec(self.cells["data"], state)
        return state, fake

    def test_held_back_paragraphs_are_split_off_before_anything_else(self):
        state, fake = self.load_data_cell()
        train, held = state["train_paragraphs"], state["held_back"]
        self.assertEqual(sorted(train + held), sorted(fake))
        self.assertTrue(set(train).isdisjoint(held))
        self.assertEqual(len(held), len(fake) - int(len(fake) * 0.9))
        self.assertEqual(tuple(state["train_ids"].shape), (len(train), 64))  # every paragraph padded or cut to 64 words

    def test_classifier_never_sees_the_giveaway_words_but_school_one_still_reads_them(self):
        state, _ = self.load_data_cell()
        giveaways = {state["word_id"].get(word) for word in ["unincorporated", "designated", "CDP"]} - {None}
        self.assertTrue(giveaways)  # the words are in the vocabulary, so school one reads them
        raw = {int(i) for i in state["train_ids"].flatten()}
        blanked = {int(i) for i in state["train_inputs"].flatten()}
        self.assertTrue(giveaways <= raw)
        self.assertTrue(giveaways.isdisjoint(blanked))
        for paragraph, label in zip(state["train_paragraphs"], state["train_labels"].tolist()):
            self.assertEqual(label, int("census-designated" in paragraph))

    def test_hiding_words_never_touches_padding_or_unknown_words_and_keys_only_hidden_places(self):
        state, _ = self.load_data_cell()
        exec(self.cells["hide-words"].split("\n\n\ntorch.manual_seed")[0], state)
        hide_words, PAD, UNK, MASK = state["hide_words"], state["PAD"], state["UNK"], state["MASK"]
        torch.manual_seed(0)
        ids = torch.randint(3, 50, (200, 64))
        ids[:, 50:] = PAD                                              # padding at the end of every row
        ids[:, 10] = UNK                                               # and one unknown word in every row
        shown, key = hide_words(ids, generator=torch.Generator().manual_seed(1))
        hidden = shown == MASK
        self.assertTrue((ids[hidden] > UNK).all())                     # only real words are ever hidden
        self.assertTrue(torch.equal(key[hidden], ids[hidden]))         # the answer key holds the true word there
        self.assertTrue((key[~hidden] == -100).all())                  # and is ignored everywhere else
        self.assertTrue(torch.equal(shown[~hidden], ids[~hidden]))     # nothing else changes
        real = ids > UNK
        self.assertAlmostEqual(hidden.sum().item() / real.sum().item(), 0.15, delta=0.02)
        again = hide_words(ids, generator=torch.Generator().manual_seed(1))[0]
        self.assertTrue(torch.equal(shown, again))                     # a fixed generator gives the same blanks

    def test_head_swap_is_one_argument_and_the_notebook_says_so(self):
        source = self.cells["fine-tune"]
        self.assertEqual(source.count("encoder.load_state_dict(start_weights)"), 1)
        self.assertIn("if start_weights is not None:", source)
        self.assertIn("fine_tune(None, k, seed)", self.cells["scratch-run"])
        self.assertIn("fine_tune(pretrained_weights, k, seed)", self.cells["pretrained-run"])

    def test_notebook_links_exist_and_image_is_committed(self):
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", self.markdown):
            if not re.match(r"[a-z]+:", target):
                self.assertTrue((self.lesson / target).exists(), target)
        self.assertTrue((self.lesson / "images" / "03-mask-input-versus-loss.jpeg").is_file())


class StageRouteTests(unittest.TestCase):
    """The Parts must keep their numbers in sync across file names, titles, the README and the route picture."""

    @classmethod
    def setUpClass(cls):
        cls.lesson = Path(__file__).resolve().parents[1]
        cls.notebooks = sorted(cls.lesson.glob("[0-9][0-9]-*.ipynb"))
        cls.readme = (cls.lesson / "README.md").read_text(encoding="utf-8")
        spec = importlib.util.spec_from_file_location("make_reader_map", cls.lesson / "scripts" / "make_reader_map.py")
        cls.reader_map = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.reader_map)

    def test_parts_are_numbered_one_to_six_in_teaching_order(self):
        names = [path.name for path in self.notebooks]
        self.assertEqual([name[:2] for name in names], ["01", "02", "03", "04", "05", "06"])
        self.assertEqual([name[3:-6] for name in names[2:]], [
            "encoder-only-masked-language-model", "decoder-only-language-model",
            "encoder-decoder-and-cross-attention", "modern-decoder-only-llm"])

    def test_each_notebook_title_and_theory_note_carry_its_file_number(self):
        for path in self.notebooks:
            with self.subTest(notebook=path.name):
                book = json.loads(path.read_text(encoding="utf-8"))
                title = next("".join(cell["source"]) for cell in book["cells"] if "# Stage 04 Transformers, Part" in "".join(cell["source"]))
                self.assertIn(f"Part {int(path.name[:2])}:", title)
                if path.name[:2] != "01":
                    self.assertTrue((self.lesson / "notes" / (path.stem + "-theory.md")).is_file())
                    checkpoint = [c for c in book["cells"] if c["cell_type"] == "markdown" and "Checkpoint" in "".join(c["source"])]
                    if path.name[:2] in {"03", "04", "05"}:
                        self.assertTrue(any(f"## Chapter {int(path.name[:2])} Checkpoint" in "".join(c["source"]) for c in checkpoint))

    def test_readme_lists_every_part_in_order_and_every_link_exists(self):
        headings = re.findall(r"^### Part (\d) — ", self.readme, flags=re.M)
        self.assertEqual(headings, ["1", "2", "3", "4", "5", "6"])
        for target in re.findall(r"\]\(((?!http)[^)#]+)(?:#[^)]*)?\)", self.readme):
            with self.subTest(link=target):
                self.assertTrue((self.lesson / target).exists())
        entry_rows = re.findall(r"^\| \[(\d)\. ", self.readme, flags=re.M)
        self.assertEqual(entry_rows, ["1", "2", "3", "4", "5", "6"])

    def test_notebook_links_to_other_parts_point_at_the_right_number(self):
        for path in self.notebooks:
            book = json.loads(path.read_text(encoding="utf-8"))
            for cell in book["cells"]:
                if cell["cell_type"] != "markdown":
                    continue
                for label, target in re.findall(r"\[Part (\d)[^\]]*\]\((0\d-[^)#]+\.ipynb)\)", "".join(cell["source"])):
                    with self.subTest(notebook=path.name, link=target):
                        self.assertEqual(target[:2], f"0{label}")
                        self.assertTrue((self.lesson / target).is_file())

    def test_route_picture_has_one_card_per_part_in_the_same_order(self):
        self.assertEqual([card[0] for card in self.reader_map.CARDS], [1, 2, 3, 4, 5, 6])
        self.assertIn("encoder-only", self.reader_map.CARDS[2][1])
        self.assertIn("decoder-only", self.reader_map.CARDS[3][1])
        self.assertIn("encoder-decoder", self.reader_map.CARDS[4][1])
        with tempfile.TemporaryDirectory() as folder:
            path = self.reader_map.main(Path(folder))
            self.assertEqual(path.name, "04-reader-map.png")
            self.assertGreater(path.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
