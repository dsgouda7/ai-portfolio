"""Draw Part 2's figures for the residual stream, dropout, fan-in/fan-out, the initialization checklist and the output head."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

BLUE, ORANGE, GREEN, PURPLE, GREY, RED = "#2a6f97", "#d97706", "#15803d", "#7c3aed", "#6b7280", "#b91c1c"


def _canvas(width: float, height: float, xmax: float, ymax: float):
    fig, axis = plt.subplots(figsize=(width, height))
    axis.set_xlim(0, xmax)
    axis.set_ylim(0, ymax)
    axis.axis("off")
    return fig, axis


def _box(axis, x, y, w, h, text, color, size=12, fill=None, bold=False, dashed=False):
    axis.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", linewidth=2,
                                  edgecolor=color, facecolor=fill or "white", linestyle="--" if dashed else "-"))
    axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color="#111827",
              fontweight="bold" if bold else "normal")


def _arrow(axis, start, end, color=GREY, width=2.2, style="-|>", rad=0.0, dashed=False):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=18, linewidth=width, color=color,
                                   connectionstyle=f"arc3,rad={rad}", linestyle="--" if dashed else "-"))


def _plus(axis, x, y):
    axis.add_patch(Circle((x, y), 0.32, facecolor="white", edgecolor=GREEN, linewidth=2.5, zorder=3))
    axis.text(x, y, "+", ha="center", va="center", fontsize=20, color=GREEN, fontweight="bold", zorder=4)


def plot_prenorm_block(stream_in: float, copy_size: float, update_size: float, stream_out: float) -> None:
    """Draw one pre-norm sub-layer: the raw stream, the normalized copy, and the update added back."""
    _, axis = _canvas(13, 5.3, 13, 5.3)
    axis.text(6.5, 5.0, "One pre-norm step (attention shown; the FFN step repeats the same pattern)",
              ha="center", fontsize=15, fontweight="bold")
    _arrow(axis, (0.3, 1.3), (12.6, 1.3), BLUE, width=7)
    axis.text(0.35, 0.55, f"the stream: this word's own running row\n(starts as its embedding, size {stream_in:.2f})",
              fontsize=12, color=BLUE, va="center")
    axis.plot([2.3, 2.3], [1.3, 3.5], color=GREY, linewidth=2.2)
    axis.plot(2.3, 1.3, "o", color=BLUE, markersize=9)
    _arrow(axis, (2.3, 3.5), (3.3, 3.5), GREY)
    _box(axis, 3.3, 3.05, 2.2, 0.9, "LayerNorm", ORANGE, bold=True)
    axis.text(3.0, 4.35, f"a normalized COPY\n(size {copy_size:.2f}, spread 1)", fontsize=12, color=ORANGE, ha="center")
    _arrow(axis, (5.5, 3.5), (6.3, 3.5), GREY)
    _box(axis, 6.3, 2.95, 3.5, 1.1, "Attention\nblend Value rows, then W_O", PURPLE, size=12)
    _arrow(axis, (9.8, 3.5), (10.6, 3.5), GREY)
    axis.plot([10.6, 10.6], [3.5, 1.62], color=GREEN, linewidth=2.5)
    _arrow(axis, (10.6, 2.2), (10.6, 1.62), GREEN, width=2.5)
    axis.text(10.85, 2.75, f"the UPDATE\n(size {update_size:.2f})\nadded to the raw stream", fontsize=12, color=GREEN, va="center")
    _plus(axis, 10.6, 1.3)
    axis.text(11.5, 0.55, f"stream after: size {stream_out:.2f}\nstill NOT normalized", fontsize=12, color=BLUE, ha="center", va="center")
    axis.text(6.5, 0.0, "Only the copy is normalized. The stream itself is never rescaled inside the block.",
              ha="center", fontsize=13, color="#111827", fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_stream_vs_copy(labels: Sequence[str], stream_sizes: Sequence[float], copy_sizes: Sequence[float],
                        big_stream_sizes: Sequence[float], big_copy_sizes: Sequence[float], big_scale: float) -> None:
    """Draw the size of the raw stream next to the normalized copy at every sub-layer of a small stack."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=False)
    steps = np.arange(len(labels))
    for axis, stream, copy, title in (
            (axes[0], stream_sizes, copy_sizes, "As built (embeddings of spread 1)"),
            (axes[1], big_stream_sizes, big_copy_sizes, f"Stress test: embeddings made {big_scale:g}x larger")):
        axis.plot(steps, stream, "o-", color=BLUE, linewidth=3, markersize=9, label="the stream (raw)")
        axis.plot(steps, copy, "s-", color=ORANGE, linewidth=3, markersize=9, label="the normalized copy the sub-layer reads")
        axis.set_ylim(0, max(stream) * 1.25)
        axis.set_xticks(steps)
        axis.set_xticklabels(labels, fontsize=11)
        axis.set_title(title, fontsize=14)
        axis.set_ylabel("typical row size (average over the six words)", fontsize=11)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=11, loc="lower right")
    fig.suptitle("The sub-layers always read a copy of the same size; the stream they add to is free to be any size", fontsize=15)
    plt.tight_layout()
    plt.show()


def plot_dropout_places(counts: dict[str, int], p: float) -> None:
    """Draw a block with the four usual dropout places, green where the notebook's layers use them."""
    _, axis = _canvas(14, 6.6, 14, 6.6)
    axis.text(7, 6.25, "Where dropout can sit in an encoder layer (numbered coin-flip marks)", ha="center",
              fontsize=15, fontweight="bold")
    _arrow(axis, (0.3, 1.5), (13.6, 1.5), BLUE, width=6)
    axis.text(0.3, 0.8, "the stream (word vectors)", fontsize=12, color=BLUE)
    _box(axis, 0.3, 3.2, 2.4, 1.0, "word + position\nvectors", GREY, size=12)
    _arrow(axis, (1.5, 3.2), (1.5, 1.55), GREY)
    marks = [("1", 1.5, 2.45, counts["embedding"]),
             ("2", 5.95, 4.55, counts["attention weights"]),
             ("3", 7.6, 2.6, counts["update"]),
             ("3", 12.6, 2.6, counts["update"]),
             ("4", 11.0, 4.55, counts["inside FFN"])]
    _box(axis, 3.1, 3.2, 1.5, 1.0, "LayerNorm", ORANGE, size=11)
    _box(axis, 4.9, 3.2, 2.1, 1.0, "Attention", PURPLE, size=12, bold=True)
    _box(axis, 8.5, 3.2, 1.3, 1.0, "LayerNorm", ORANGE, size=11)
    _box(axis, 10.0, 3.2, 2.0, 1.0, "FFN", PURPLE, size=12, bold=True)
    for x0, x1 in ((4.6, 4.9), (9.8, 10.0)):
        _arrow(axis, (x0 - 0.02, 3.7), (x1, 3.7), GREY)
    for tap, x_end in ((3.0, 3.1), (8.4, 8.5)):
        axis.plot([tap, tap], [1.5, 3.7], color=GREY, linewidth=2)
        _arrow(axis, (tap, 3.7), (x_end, 3.7), GREY)
    for x_line, x_from in ((7.6, 7.0), (12.6, 12.0)):
        axis.plot([x_from, x_line, x_line], [3.7, 3.7, 1.85], color=GREEN, linewidth=2.5)
        _plus(axis, x_line, 1.5)
    for tag, x, y, count in marks:
        used = count > 0
        axis.add_patch(Circle((x, y), 0.3, facecolor=GREEN if used else "#e5e7eb", edgecolor=GREEN if used else GREY,
                              linewidth=2, zorder=5))
        axis.text(x, y, tag, ha="center", va="center", fontsize=14, fontweight="bold",
                  color="white" if used else GREY, zorder=6)
    axis.text(1.95, 2.45, "on the word vectors,\nbefore layer 1", fontsize=10.5, ha="left", va="center", color="#111827")
    axis.text(5.95, 5.1, "on the weights that decide\nwho looks at whom", fontsize=11, ha="center", color="#111827")
    axis.text(7.15, 2.6, "on each update,\nbefore the add", fontsize=11, ha="right", va="center", color="#111827")
    axis.text(12.15, 2.6, "same, for\nthe FFN update", fontsize=11, ha="right", va="center", color="#111827")
    axis.text(11.0, 5.1, "inside the FFN,\nafter the GELU", fontsize=11, ha="center", color="#111827")
    axis.text(7, 0.2,
              f"Green = this notebook's EncoderLayer has it (p = {p:g}); grey = it does not.\n"
              "1 lives in the model around the layers (Part 5's `embed_drop`); 4 is an optional design choice we skip.",
              ha="center", fontsize=11.5, color="#111827")
    plt.tight_layout()
    plt.show()


def plot_fan_in_fan_out(n_in: int, n_out: int) -> None:
    """Draw one linear layer twice: one output unit adds up fan_in terms, one input collects feedback from fan_out units."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    top = max(n_in, n_out)
    in_y = np.linspace(top - 0.5, 0.5, n_in) if n_in > 1 else np.array([top / 2])
    out_y = np.linspace(top - 0.5 - (top - n_out) / 2, 0.5 + (top - n_out) / 2, n_out) if n_out > 1 else np.array([top / 2])
    mid_out, mid_in = n_out // 2, n_in // 2
    for axis, mode in zip(axes, ("forward", "backward")):
        axis.set_xlim(-1.8, 5.8)
        axis.set_ylim(-0.8, top + 0.9)
        axis.axis("off")
        for i in range(n_in):
            for j in range(n_out):
                axis.plot([0, 4], [in_y[i], out_y[j]], color="#d1d5db", linewidth=1)
        if mode == "forward":
            for i in range(n_in):
                axis.plot([0, 4], [in_y[i], out_y[mid_out]], color=ORANGE, linewidth=2.6)
            axis.set_title(f"Forward: ONE output unit adds up fan_in = {n_in} products", fontsize=13, color=ORANGE)
            axis.text(5.0, out_y[mid_out], "this unit\nsums\nfan_in\nterms", fontsize=11, color=ORANGE, va="center")
        else:
            for j in range(n_out):
                axis.plot([0, 4], [in_y[mid_in], out_y[j]], color=PURPLE, linewidth=2.6)
            axis.set_title(f"Backward: ONE input number gathers feedback from\nfan_out = {n_out} units", fontsize=13, color=PURPLE)
            axis.text(-0.3, in_y[mid_in] + 0.55, "this number\nsums fan_out\nterms of feedback", fontsize=11, color=PURPLE, ha="right", va="center")
        axis.scatter(np.zeros(n_in), in_y, s=420, color="#bfdbfe", edgecolor=BLUE, zorder=3, linewidth=2)
        axis.scatter(np.full(n_out, 4.0), out_y, s=420, color="#fde68a", edgecolor=ORANGE, zorder=3, linewidth=2)
        axis.text(0, -0.55, f"{n_in} inputs\n(the layer's input width)", ha="center", fontsize=11, color=BLUE)
        axis.text(4, -0.55, f"{n_out} outputs\n(the layer's output width)", ha="center", fontsize=11, color=ORANGE)
    fig.suptitle(f"nn.Linear({n_in}, {n_out}): its weight table has {n_out} rows (one per output) x {n_in} columns (one per input)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_weight_range_vs_width(widths: Sequence[int], limits: dict[str, Sequence[float]],
                               spreads: dict[str, Sequence[float]]) -> None:
    """Draw the weight range and the measured output spread against layer width for fixed and width-scaled starts."""
    colors = {"fixed +-1": RED, "huge fixed +-32,264": "#7f1d1d", "PyTorch default": BLUE, "Xavier": GREEN}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for axis, data, title, ylabel in (
            (axes[0], limits, "How wide the starting weights are", "largest starting weight (+-)"),
            (axes[1], spreads, "What one layer then outputs (input spread 1)", "spread of the layer's output numbers")):
        for name, values in data.items():
            axis.plot(widths, values, "o-", color=colors[name], linewidth=3, markersize=8, label=name)
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xticks(list(widths))
        axis.set_xticklabels([str(w) for w in widths], fontsize=11)
        axis.minorticks_off()
        axis.set_xlabel("layer width (fan_in = how many numbers go in)", fontsize=12)
        axis.set_ylabel(ylabel, fontsize=12)
        axis.set_title(title, fontsize=14)
        axis.grid(alpha=0.25)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.5)
    axes[1].text((widths[0] * widths[-1]) ** 0.5, 1.7, "ideal: about 1", fontsize=11, ha="center")
    axes[0].legend(fontsize=11, loc="center left")
    fig.suptitle("A fixed range is right for one width only; scaling by width keeps the output steady", fontsize=15)
    plt.tight_layout()
    plt.show()


CHECKLIST_ITEMS = [
    ("twins", "Different random starting numbers (no twins)", "5.1"),
    ("scale", "Spread shrinks as the layer gets wider (about 1/sqrt(width))", "5.2"),
    ("recipe", "A recipe that fits the activation (Xavier, Kaiming, default)", "5.3"),
    ("bias", "Biases start at zero", "5.3"),
    ("once", "Set once, at the end of __init__ (self.apply)", "5.4"),
    ("norm", "Normalization between sub-layers", "5.5"),
    ("resid", "Residual shortcuts keep a direct path", "5.5"),
    ("depth", "Depth-scaled output projections (very deep stacks)", "5.5"),
    ("warmup", "Warmup and a sensible learning rate", "5.5"),
    ("head", "Small output head: the first loss starts near chance", "5.6"),
    ("check", "Practical check: spread and gradient size on one batch", "5.7"),
]


def checklist(done: Sequence[str], new: Sequence[str] = (), named: Sequence[str] = ()) -> None:
    """Draw the initialization checklist: ticked = covered, highlighted = covered in this section, amber = named only."""
    count = len(CHECKLIST_ITEMS)
    _, axis = _canvas(12, 0.52 * count + 1.1, 12, count + 1.6)
    axis.text(0.1, count + 1.1, "Initialization checklist: everything a stable start needs", fontsize=15, fontweight="bold")
    for row, (key, text, section) in enumerate(CHECKLIST_ITEMS):
        y = count - row - 0.2
        if key in new:
            axis.add_patch(Rectangle((0.0, y - 0.4), 11.9, 0.8, facecolor="#fef3c7", edgecolor="none"))
        ticked, named_only = key in done, key in named
        axis.add_patch(Rectangle((0.2, y - 0.25), 0.5, 0.5, facecolor="#dcfce7" if ticked else "white",
                                 edgecolor=GREEN if ticked else (ORANGE if named_only else GREY), linewidth=2.2,
                                 linestyle="--" if named_only else "-"))
        if ticked:
            axis.plot([0.3, 0.43, 0.62], [y, y - 0.15, y + 0.17], color=GREEN, linewidth=3.2, solid_capstyle="round")
        elif named_only:
            axis.text(0.45, y, "~", ha="center", va="center", fontsize=16, color=ORANGE, fontweight="bold")
        axis.text(1.0, y, text, fontsize=12.5, va="center", color="#111827" if (ticked or named_only) else GREY,
                  fontweight="bold" if key in new else "normal")
        axis.text(11.6, y, f"Sec. {section}", fontsize=11, va="center", ha="right", color=GREY)
        if named_only:
            axis.text(9.6, y, "named, not built", fontsize=10.5, va="center", ha="right", color=ORANGE)
    axis.set_ylim(-0.1, count + 1.6)
    plt.tight_layout()
    plt.show()


def plot_row_through_blocks(token: str, rows: np.ndarray, correction_sizes: Sequence[float],
                            similarity_kept: Sequence[float], similarity_replaced: Sequence[float],
                            sum_check: float) -> None:
    """Draw one word's vector after every block, plus how much of the starting vector survives with and without the shortcut."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    names = ["start (embedding)"] + [f"after block {i}" for i in range(1, len(rows))]
    axis = axes[0]
    limit = np.abs(rows).max()
    axis.imshow(rows, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for i in range(rows.shape[0]):
        for j in range(rows.shape[1]):
            axis.text(j, i, f"{rows[i, j]:.1f}", ha="center", va="center", fontsize=8.5)
    axis.set_yticks(range(len(names)))
    axis.set_yticklabels(names, fontsize=11)
    axis.set_xticks(range(rows.shape[1]))
    axis.set_xticklabels(range(1, rows.shape[1] + 1), fontsize=9)
    axis.set_xlabel(f"the {rows.shape[1]} numbers of the word vector (same slots every time)", fontsize=11)
    axis.set_title(f"'{token}' keeps one word vector of {rows.shape[1]} numbers; the values change", fontsize=13)
    for i, size in enumerate(correction_sizes, 1):
        axis.text(rows.shape[1] - 0.3, i - 0.5, f"+ correction {i}\n(size {size:.2f})", ha="left", va="center",
                  fontsize=10, color=GREEN, fontweight="bold")
    axis.set_xlim(-0.5, rows.shape[1] + 2.6)
    axis = axes[1]
    steps = np.arange(len(similarity_kept))
    axis.plot(steps, similarity_kept, "o-", color=GREEN, linewidth=3, markersize=9, label="our block: add the correction")
    axis.plot(steps, similarity_replaced, "s-", color=RED, linewidth=3, markersize=9, label="no shortcut: replace the word vector")
    axis.axhline(0, color="black", linewidth=1)
    axis.set_ylim(-1.05, 1.1)
    axis.set_xticks(steps)
    axis.set_xlabel("blocks passed", fontsize=11)
    axis.set_ylabel("similarity to the starting word vector\n(1 = same direction)", fontsize=11)
    axis.set_title("How much of the original word vector is still in there", fontsize=13)
    axis.legend(fontsize=10, loc="lower left")
    axis.grid(alpha=0.25)
    fig.text(0.5, 0.01, f"Constant: the shape and the starting vector inside the sum. Final vector = start + corrections 1..{len(correction_sizes)} "
             f"(largest difference {sum_check:.0e}).", ha="center", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.show()


def plot_start_loss(vocab_sizes: Sequence[int], chance: Sequence[float], names: Sequence[str],
                    losses: dict[str, Sequence[float]]) -> None:
    """Draw the loss before any training for several output-head starts, against the chance line ln(vocabulary size)."""
    palette = [BLUE, GREEN, PURPLE, RED]
    fig, axes = plt.subplots(1, len(vocab_sizes) + 1, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for k, (axis, vocab, floor) in enumerate(zip(axes, vocab_sizes, chance)):
        values = [losses[name][k] for name in names]
        axis.bar(range(len(names)), values, color=palette[:len(names)])
        axis.axhline(floor, color="black", linestyle="--", linewidth=2, label=f"chance = ln({vocab:,}) = {floor:.2f}")
        axis.legend(fontsize=11, loc="upper left")
        for i, value in enumerate(values):
            axis.text(i, value, f"{value:.2f}\n({value - floor:+.2f})", ha="center", va="bottom", fontsize=10)
        axis.set_xticks(range(len(names)))
        axis.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=10)
        axis.set_ylim(0, max(values) * 1.22)
        axis.set_title(f"Starting loss, {vocab:,}-word vocabulary", fontsize=13)
        axis.set_ylabel("loss before any training", fontsize=11)
    axis = axes[-1]
    width = 0.8 / len(vocab_sizes)
    for k, vocab in enumerate(vocab_sizes):
        excess = [max(losses[name][k] - chance[k], 1e-3) for name in names]
        axis.bar(np.arange(len(names)) + (k - 0.5) * width, excess, width, label=f"{vocab:,} words",
                 color=["#9ca3af", "#4b5563"][k % 2])
    axis.set_yscale("log")
    axis.set_ylim(5e-4, 100)
    axis.axhline(0.05, color=ORANGE, linestyle=":", linewidth=2.5, label="0.05 above chance")
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=10)
    axis.set_ylabel("how far above chance (log scale)", fontsize=11)
    axis.set_title("Both vocabularies side by side", fontsize=13)
    axis.legend(fontsize=10, loc="upper left")
    fig.suptitle("A starting output head should start near chance: only width-aware sizes do", fontsize=15)
    plt.tight_layout()
    plt.show()
