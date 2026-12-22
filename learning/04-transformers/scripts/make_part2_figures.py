"""Draw Part 2's figures, plus the dropout curve that Part 5 shows, from the notebooks' own results.

Run from anywhere:
    python scripts/make_part2_figures.py [--out IMAGE_DIR] [--with-dropout-curve]

02-complete-transformer-block.ipynb keeps only the learning code. This script runs that
notebook's compute cells (looked up by cell id) and draws what they produced, so every
figure shows the notebook's real numbers and none is retyped by hand.

The dropout curve repeats the training runs of 05-encoder-decoder-and-cross-attention.ipynb (several minutes) and needs the
corpus and tokenizer the notebook uses, so it only runs with --with-dropout-curve.
If you rename or split a notebook cell below, update the ids in FAST_CELLS / CURVE_CELLS.
"""

import argparse
import contextlib
import io
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle


LESSON = Path(__file__).resolve().parents[1]
NOTEBOOK = LESSON / "02-complete-transformer-block.ipynb"
# The dropout comparison lives with the encoder-decoder, so cells are looked up in both notebooks.
NOTEBOOKS = [NOTEBOOK, LESSON / "05-encoder-decoder-and-cross-attention.ipynb"]

# Setup, the labelled-slot split, the attention module, the FFN, LayerNorm, the block, the residual test and the wiring masks.
FAST_CELLS = ["fecd2672", "layout-labelled-rows-compute", "0850d7a5", "b38fafc9", "f81edb6b", "3e263a18",
              "fam-grids"]
# Setup, the whole short encoder-decoder, its training, and the three-dropout comparison.
CURVE_CELLS = ["fecd2672", "short-data", "short-block", "short-ffn", "short-encoder-layer",
               "short-decoder-layer", "short-model", "short-run", "short-train", "7d28c652"]


def run_cells(names):
    """Execute the named notebook code cells in one shared namespace and return it."""
    cells = {}
    for path in NOTEBOOKS:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells.update({cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"})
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


def score_word_pairs(state):
    """Score the notebook's labelled slots word against word, with and without swapping words and heads.

    The slot labels are divided by 100 to make queries, the word order is reversed to make different keys,
    and 1 is added to make different values. These are artificial test values, not trained ones.
    """
    tokens, d_model, heads = state["TOKENS"], state["D_MODEL"], state["NUM_HEADS"]
    width, sat, cat = state["layout_width"], state["layout_sat"], state["TOKENS"].index("cat")
    q_word = state["layout_word_heads"].float() / 100                      # (1, words, heads, width)
    k_word = q_word.flip(1)
    wrong = q_word @ k_word.transpose(-2, -1)                              # (1, words, heads, heads)
    q, k = q_word.transpose(1, 2), k_word.transpose(1, 2)                  # (1, heads, words, width)
    v = q + 1.0
    scores = q @ k.transpose(-2, -1)                                       # (1, heads, words, words)
    products = q[0, 0, sat] * k[0, 0, cat]
    torch.testing.assert_close(scores[0, 0, sat, cat], products.sum())
    weights = torch.softmax(scores / math.sqrt(width), dim=-1)
    blended = weights @ v                                                  # (1, heads, words, width)
    joined = blended.transpose(1, 2).contiguous().view(1, len(tokens), d_model)
    torch.testing.assert_close(joined[0, sat].view(heads, width), blended[0, :, sat])
    return {"wrong": wrong, "scores": scores, "products": products, "blended": blended, "joined": joined}


def word_pair_tables(state, out):
    tokens, sat, cat = state["TOKENS"], state["layout_sat"], state["TOKENS"].index("cat")
    result = score_word_pairs(state)
    wrong, scores, products = result["wrong"], result["scores"], result["products"]
    heads = scores.shape[1]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    sns.heatmap(wrong[0, sat].numpy(), ax=axes[0], cmap="Reds", cbar=False, annot=True, fmt=".1f", annot_kws={"fontsize": 8},
                xticklabels=[f"head {i}" for i in range(heads)], yticklabels=[f"head {i}" for i in range(heads)])
    axes[0].set_title(f"Without the swap {tuple(wrong.shape)}:\nheads compared inside the word 'sat'\n(runs, but the wrong question)",
                      fontsize=10)
    sns.heatmap(scores[0, 0].numpy(), ax=axes[1], cmap="Blues", cbar=False, annot=True, fmt=".1f", annot_kws={"fontsize": 8},
                xticklabels=tokens, yticklabels=tokens)
    axes[1].add_patch(Rectangle((cat, sat), 1, 1, fill=False, edgecolor="#b91c1c", linewidth=3))
    axes[1].set_xlabel("source word")
    axes[1].set_ylabel("asking word")
    axes[1].set_title(f"With the swap {tuple(scores.shape)}:\nhead 0's own word-by-word table\n(red box: sat -> cat)", fontsize=10)
    axes[2].bar(range(len(products)), products.numpy(), color="#2a6f97")
    axes[2].set_xticks(range(len(products)), [f"feature {i}" for i in range(len(products))], fontsize=8)
    axes[2].set_ylabel("Q x K for one feature")
    axes[2].set_title(f"sat -> cat in head 0: {len(products)} matching products\nadd up to the red box: "
                      f"{products.sum().item():.3f} = {scores[0, 0, sat, cat].item():.3f}", fontsize=10)
    return save(figure, out, "02-word-pair-tables.png")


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


def normalize_each_row(state):
    """Shift one word's row by +8, stretch another's by 5, and let nn.LayerNorm even all rows out."""
    tokens, width = state["TOKENS"], state["D_MODEL"]
    torch.manual_seed(state["SEED"])
    raw = torch.randn(len(tokens), width)
    raw[1] += 8.0
    raw[4] *= 5.0
    normalized = torch.nn.LayerNorm(width)(raw).detach()
    means, spreads = normalized.mean(dim=-1), normalized.std(dim=-1, unbiased=False)
    assert means.abs().max() < 1e-5 and (spreads - 1).abs().max() < 1e-4
    return raw, normalized


def layernorm_before_after(state, out):
    tokens, width = state["TOKENS"], state["D_MODEL"]
    raw, normalized = normalize_each_row(state)
    figure, axes = plt.subplots(1, 3, figsize=(16, 3.8), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for axis, matrix, title in [
        (axes[0], raw, "Before LayerNorm: offsets and scales drift"),
        (axes[1], normalized, "After LayerNorm: each word row is conditioned"),
    ]:
        sns.heatmap(matrix.numpy(), ax=axis, cmap="RdBu_r", center=0, yticklabels=tokens,
                    xticklabels=[f"d{i}" for i in range(width)])
        axis.set_title(title)
    places = range(len(tokens))
    for values, label, style in [(raw.mean(dim=-1), "centre before", "o--"), (raw.std(dim=-1, unbiased=False), "spread before", "s--"),
                                 (normalized.mean(dim=-1), "centre after", "o-"), (normalized.std(dim=-1, unbiased=False), "spread after", "s-")]:
        axes[2].plot(places, values.numpy(), style, label=label)
    axes[2].set_xticks(places, tokens)
    axes[2].set_title("Each word row's centre (mean) and spread (std)", fontsize=10)
    axes[2].legend(fontsize=8)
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
    axis.set_title("Same model, three dropout settings")
    axis.legend()
    return save(figure, out, "05-dropout-held-back-loss.png")


FAST_FIGURES = [word_pair_tables, attention_head_weights, layernorm_before_after,
                block_corrections, residual_gradient, who_may_look_at_whom]
FIGURE_FILENAMES = ["02-word-pair-tables.png", "02-attention-head-weights.png",
                    "02-layernorm-before-after.png", "02-block-corrections.png", "02-residual-gradient.png",
                    "02-who-may-look-at-whom.png", "05-dropout-held-back-loss.png"]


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
