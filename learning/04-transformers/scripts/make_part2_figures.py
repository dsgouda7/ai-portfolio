"""Draw Part 2's figures from the notebook's own results.

Run from anywhere:
    python scripts/make_part2_figures.py [--out IMAGE_DIR] [--with-dropout-curve]

02-complete-transformer-block.ipynb keeps only the learning code. This script runs that
notebook's compute cells (looked up by cell id) and draws what they produced, so every
figure shows the notebook's real numbers and none is retyped by hand.

The dropout curve repeats the notebook's training runs (several minutes) and needs the
corpus and tokenizer the notebook uses, so it only runs with --with-dropout-curve.
If you rename or split a notebook cell below, update the ids in FAST_CELLS / CURVE_CELLS.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap


LESSON = Path(__file__).resolve().parents[1]
NOTEBOOK = LESSON / "02-complete-transformer-block.ipynb"

# Setup, the attention module, the FFN, LayerNorm, the block, the residual test and the wiring masks.
FAST_CELLS = ["fecd2672", "0850d7a5", "b38fafc9", "4420a3da", "f81edb6b", "3e263a18", "fam-grids"]
# Setup, the whole short encoder-decoder, its training, and the three-dropout comparison.
CURVE_CELLS = ["fecd2672", "short-data", "short-block", "short-ffn", "short-encoder-layer",
               "short-decoder-layer", "short-model", "short-run", "short-train", "7d28c652"]


def run_cells(names):
    """Execute the named notebook code cells in one shared namespace and return it."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}
    state = {"__vsc_ipynb_file__": str(NOTEBOOK)}
    with contextlib.redirect_stdout(io.StringIO()):
        for name in names:
            exec(cells[name], state)
    return state


def save(figure, out, filename):
    figure.tight_layout()
    path = out / filename
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)
    return path


def attention_head_weights(state, out):
    weights, tokens = state["head_weights"][0].detach().numpy(), state["TOKENS"]
    figure, axes = plt.subplots(1, len(weights), figsize=(15, 3.5))
    for head, axis in enumerate(axes):
        sns.heatmap(weights[head], ax=axis, cmap="mako", cbar=False, xticklabels=tokens,
                    yticklabels=tokens, vmin=0, vmax=weights.max())
        axis.set_title(f"Head {head}")
        axis.set_xlabel("Key")
        if head == 0:
            axis.set_ylabel("Query")
    figure.suptitle("Random initialization already gives independent routing tables; training makes them useful")
    return save(figure, out, "02-attention-head-weights.png")


def ffn_activations(state, out):
    tokens = state["TOKENS"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for axis, values, title in [
        (axes[0], state["expanded"], f"Expanded private workspace: width {state['D_FF']}"),
        (axes[1], state["ffn_output"], f"Projected back: width {state['D_MODEL']}"),
    ]:
        sns.heatmap(values[0].numpy(), ax=axis, cmap="RdBu_r", center=0, yticklabels=tokens, xticklabels=False)
        axis.set_title(title)
    return save(figure, out, "02-ffn-activations.png")


def layernorm_before_after(state, out):
    tokens, width = state["TOKENS"], state["D_MODEL"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for axis, matrix, title in [
        (axes[0], state["raw_activations"], "Before LayerNorm: offsets and scales drift"),
        (axes[1], state["normalized_activations"].detach(), "After LayerNorm: each token is conditioned"),
    ]:
        sns.heatmap(matrix.numpy(), ax=axis, cmap="RdBu_r", center=0, yticklabels=tokens,
                    xticklabels=[f"d{i}" for i in range(width)])
        axis.set_title(title)
    return save(figure, out, "02-layernorm-before-after.png")


def block_corrections(state, out):
    figure, axis = plt.subplots(figsize=(8, 3.5))
    axis.bar(state["TOKENS"], state["input_change"].numpy(), color="#2a6f97")
    axis.set_title("Each token keeps the residual stream and receives a learned correction")
    axis.set_ylabel("correction norm")
    axis.tick_params(axis="x", rotation=25)
    return save(figure, out, "02-block-corrections.png")


def residual_gradient(state, out):
    figure, axis = plt.subplots(figsize=(6.5, 3.7))
    axis.bar(["No residual", "Residual"], [state["plain_gradient"], state["residual_gradient"]],
             color=["#b91c1c", "#15803d"])
    axis.set_yscale("log")
    axis.set_ylabel("input gradient norm (log scale)")
    axis.set_title(f"Gradient reaching the input after {state['depth']} transformations")
    return save(figure, out, "02-residual-gradient.png")


def who_may_look_at_whom(state, out):
    words = ["the", "cat", "sat", "on", "the", "mat"]
    source, target = ["the", "cat", "sat"], ["<start>", "on", "the"]
    grids = [("Encoder-only", state["everyone"], words, words),
             ("Decoder-only", state["earlier"], words, words),
             ("Encoder-decoder:\nthe writer's own words", state["writer"], target, target),
             ("Encoder-decoder:\nthe writer reads the source", state["notes"], target, source)]
    figure, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for axis, (title, grid, rows, columns) in zip(axes, grids):
        axis.imshow(grid.int(), cmap=ListedColormap(["#e5e7eb", "#2563eb"]), vmin=0, vmax=1)
        axis.set_xticks(range(len(columns)), columns, rotation=45)
        axis.set_yticks(range(len(rows)), rows)
        axis.set_title(title, fontsize=10)
    return save(figure, out, "02-who-may-look-at-whom.png")


def dropout_held_back_loss(state, out):
    epochs = state["CURVE_EPOCHS"]
    figure, axis = plt.subplots(figsize=(8, 4))
    for dropout, curve in state["curves"].items():
        axis.plot(range(1, epochs + 1), curve, marker="o", markersize=3, label=f"dropout {dropout}")
    axis.set_xlabel("epoch")
    axis.set_ylabel("held-back loss")
    axis.set_ylim(5.0, 6.8)
    axis.set_title("Same model, three dropout settings")
    axis.legend()
    return save(figure, out, "02-dropout-held-back-loss.png")


FAST_FIGURES = [attention_head_weights, ffn_activations, layernorm_before_after,
                block_corrections, residual_gradient, who_may_look_at_whom]
FIGURE_FILENAMES = ["02-attention-head-weights.png", "02-ffn-activations.png", "02-layernorm-before-after.png",
                    "02-block-corrections.png", "02-residual-gradient.png", "02-who-may-look-at-whom.png",
                    "02-dropout-held-back-loss.png"]


def main(out: Path = LESSON / "images", with_dropout_curve: bool = False) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    state = run_cells(FAST_CELLS)
    written = [draw(state, out) for draw in FAST_FIGURES]
    if with_dropout_curve:
        written.append(dropout_held_back_loss(run_cells(CURVE_CELLS), out))
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=LESSON / "images")
    parser.add_argument("--with-dropout-curve", action="store_true",
                        help="also repeat the dropout training runs (several minutes)")
    arguments = parser.parse_args()
    for path in main(arguments.out, arguments.with_dropout_curve):
        print("Saved", path)
