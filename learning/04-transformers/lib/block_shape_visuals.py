"""Part 2 figures: word-vector tables, shape boxes, head splitting, symbolic scores and the causal mask."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch, Rectangle

HEAD_COLORS = ("#bfdbfe", "#fde68a", "#bbf7d0", "#fbcfe8")
EDGE = "#374151"
ASK_COLOR, LOOK_COLOR, MIX_COLOR = "#fbbf24", "#93c5fd", "#86efac"


def _array(values) -> np.ndarray:
    return values.detach().cpu().numpy() if hasattr(values, "detach") else np.asarray(values)


def _cell(axis: Axes, x: float, y: float, width: float, height: float, text: str = "",
          color: str = "white", size: float = 12, bold: bool = False, edge: str = EDGE,
          line: float = 1.0) -> None:
    axis.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor=edge, linewidth=line))
    if text:
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=size,
                  fontweight="bold" if bold else "normal")


def _open_axis(axis: Axes, width: float, height: float) -> None:
    axis.set_xlim(-0.2, width)
    axis.set_ylim(height, -0.2)
    axis.set_aspect("equal")
    axis.axis("off")


def show_sentence_as_table(tokens: Sequence[str], vectors, shown: int, focus: int) -> None:
    """Draw the sentence as a table: one row per word, each row is that word's vector."""
    table = _array(vectors)
    words, width = table.shape
    cw, ch, left, top = 1.15, 0.8, 1.6, 1.3
    fig, axis = plt.subplots(figsize=(12.5, 6.2))
    _open_axis(axis, left + (shown + 1) * cw + 4.9, top + words * ch + 0.9)
    axis.text(left + shown * cw / 2, 0.45, f"numbers 0 to {width - 1} of each word's vector (first {shown} shown)",
              ha="center", fontsize=13, color="#374151")
    for j in range(shown):
        axis.text(left + (j + 0.5) * cw, top - 0.25, f"#{j}", ha="center", va="center", fontsize=12, color="#6b7280")
    for i, token in enumerate(tokens):
        axis.text(left - 0.15, top + (i + 0.5) * ch, token, ha="right", va="center", fontsize=14, fontweight="bold")
        for j in range(shown):
            _cell(axis, left + j * cw, top + i * ch, cw, ch, f"{table[i, j]:+.1f}",
                  color="#fef3c7" if i == focus else "white", size=12)
        _cell(axis, left + shown * cw, top + i * ch, cw, ch, "...", color="#f3f4f6", size=12)
    axis.add_patch(Rectangle((left, top + focus * ch), (shown + 1) * cw, ch, fill=False,
                             edgecolor="#b45309", linewidth=3.5))
    axis.annotate(f"one ROW = the word vector\nfor '{tokens[focus]}': {width} numbers",
                  xy=(left + (shown + 1) * cw, top + (focus + 0.5) * ch),
                  xytext=(left + (shown + 1) * cw + 0.6, top + (focus + 0.5) * ch + 1.7),
                  fontsize=14, color="#b45309", fontweight="bold", va="center",
                  arrowprops={"arrowstyle": "-|>", "color": "#b45309", "linewidth": 2})
    axis.text(left - 1.5, top + words * ch / 2, f"{words} words", rotation=90, ha="center", va="center",
              fontsize=13, color="#374151")
    axis.text(left + (shown + 1) * cw + 0.6, top + words * ch - 0.1,
              f"whole table: {words} rows x {width} columns", fontsize=13, color="#374151", va="center")
    axis.set_title("The sentence as a table: each row is one word's vector", fontsize=15, pad=8)
    plt.tight_layout()
    plt.show()


def _shape_panel(axis: Axes, title: str, shape: Sequence[int], word_names: Sequence[str]) -> None:
    sentences, heads, words, per_head = shape
    cw, ch, head_gap, group_gap = 0.55, 0.42, 0.45, 0.9
    box_w, box_h = per_head * cw, words * ch
    group_w = heads * box_w + (heads - 1) * head_gap
    total_w = 1.9 + sentences * group_w + (sentences - 1) * group_gap + 0.3
    _open_axis(axis, total_w, box_h + 2.6)
    for s in range(sentences):
        gx = 1.9 + s * (group_w + group_gap)
        axis.add_patch(FancyBboxPatch((gx - 0.2, 0.55), group_w + 0.4, box_h + 1.25, boxstyle="round,pad=0.05",
                                      facecolor="#f3f4f6", edgecolor="#6b7280", linewidth=1.5))
        axis.text(gx + group_w / 2, 0.2, f"sentence {s + 1} of {sentences}", ha="center", va="center",
                  fontsize=14, fontweight="bold", color="#1f2937")
        for h in range(heads):
            bx = gx + h * (box_w + head_gap)
            axis.text(bx + box_w / 2, 0.95, f"head {h + 1}", ha="center", va="center", fontsize=12)
            for w in range(words):
                for f in range(per_head):
                    _cell(axis, bx + f * cw, 1.15 + w * ch, cw, ch, color=HEAD_COLORS[h % 4], line=0.8)
            if s == 0 and h == 0:
                for w in range(words):
                    axis.text(bx - 0.1, 1.15 + (w + 0.5) * ch, word_names[w % len(word_names)], ha="right",
                              va="center", fontsize=11)
            if s == 0 and h == heads - 1:
                axis.annotate("", xy=(bx + box_w, 1.15 + box_h + 0.2), xytext=(bx, 1.15 + box_h + 0.2),
                              arrowprops={"arrowstyle": "<->", "color": EDGE})
                axis.text(bx + box_w / 2, 1.15 + box_h + 0.5, f"{per_head} numbers", ha="center", va="center",
                          fontsize=11)
    axis.text(0.0, 1.15 + box_h / 2, f"{words} words\n(one row\neach)", ha="left", va="center", fontsize=11,
              color="#374151")
    axis.set_title(f"{title}: shape {tuple(shape)} = {sentences} sentence{'s' * (sentences != 1)}, "
                   f"{heads} heads, {words} words, {per_head} numbers per head", fontsize=14, pad=6)


def show_shape_boxes(shapes: Sequence[tuple[str, Sequence[int]]], word_names: Sequence[str]) -> None:
    """Draw each (sentences, heads, words, numbers) shape as labelled boxes: sentences hold heads, heads hold one line per word."""
    fig, axes = plt.subplots(len(shapes), 1, figsize=(13, 4.6 * len(shapes)))
    for axis, (title, shape) in zip(np.atleast_1d(axes), shapes):
        _shape_panel(axis, title, shape, word_names)
    plt.tight_layout()
    plt.show()


def show_split_into_heads(ids, tokens: Sequence[str], heads: int, focus: int) -> None:
    """Draw a words-by-numbers table, its split into head strips (view), then the strips grouped by head (transpose)."""
    table = _array(ids).astype(int)
    words, width = table.shape
    per_head = width // heads
    cw, ch, left = 1.15, 0.62, 1.7
    steps = [
        (f"1. Original: {words} words x {width} numbers, shape (1, {words}, {width})", 0.0, False),
        (f"2. view: cut each word's numbers into {heads} strips of {per_head}, shape (1, {words}, {heads}, {per_head})", 0.45, False),
        (f"3. transpose: one sheet per head, every word on every sheet, shape (1, {heads}, {words}, {per_head})", 1.9, True),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 3 * (words * ch + 1.7)))
    for axis, (title, gap, sheets) in zip(axes, steps):
        _open_axis(axis, left + width * cw + (heads - 1) * gap + 0.3, words * ch + 1.2)
        axis.set_title(title, fontsize=14, loc="left", pad=6)
        for h in range(heads):
            x0 = left + h * (per_head * cw + gap)
            if gap:
                axis.text(x0 + per_head * cw / 2, 0.2, f"head {h}", ha="center", va="center", fontsize=12,
                          fontweight="bold")
            if sheets:
                axis.add_patch(Rectangle((x0 - 1.1, 0.4), per_head * cw + 1.15, words * ch + 0.2, fill=False,
                                         edgecolor="#6b7280", linewidth=1.5, linestyle="--"))
            for w in range(words):
                if sheets or h == 0:
                    axis.text(x0 - 0.1, 0.5 + (w + 0.5) * ch, tokens[w], ha="right", va="center", fontsize=13,
                              fontweight="bold")
                for f in range(per_head):
                    slot = int(table[w, h * per_head + f])
                    mine = w == focus
                    _cell(axis, x0 + f * cw, 0.5 + w * ch, cw, ch, f"{tokens[slot // width]}.f{slot % width}",
                          color=HEAD_COLORS[h % 4], size=11, bold=mine, edge="#b45309" if mine else EDGE,
                          line=2.4 if mine else 1.0)
    fig.text(0.5, 0.005, "each box is named word.feature: 'cat.f5' is the 6th number of cat's vector; the bold border follows one word",
             ha="center", fontsize=12, color="#374151")
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    plt.show()


def show_symbolic_score(tokens: Sequence[str], asking: int, source: int, head: int,
                        query_values: Sequence[float], key_values: Sequence[float]) -> None:
    """Draw which named numbers multiply and add to give one word-pair score for one head."""
    q, k = _array(query_values), _array(key_values)
    products = q * k
    score = float(products.sum())
    n = len(q)
    a, s = tokens[asking], tokens[source]
    cw, gap = 2.6, 0.8
    fig, axis = plt.subplots(figsize=(15, 7.6))
    axis.set_xlim(-3.6, n * (cw + gap) + 7.0)
    axis.set_ylim(9.9, -0.3)
    axis.axis("off")
    rows = {"q": 0.9, "k": 3.1, "p": 5.4, "s": 7.7}
    axis.text(-3.4, rows["q"] + 0.55, f"{a}'s query\n(head {head})", fontsize=13, va="center", fontweight="bold")
    axis.text(-3.4, rows["k"] + 0.55, f"{s}'s key\n(head {head})", fontsize=13, va="center", fontweight="bold")
    axis.text(-3.4, rows["p"] + 0.55, "multiply\nmatching\nnumbers", fontsize=13, va="center", fontweight="bold")
    for f in range(n):
        x = f * (cw + gap)
        _cell(axis, x, rows["q"], cw, 1.1, f"q_{a}.h{head}.f{f}\n{q[f]:+.2f}", color=ASK_COLOR, size=11)
        _cell(axis, x, rows["k"], cw, 1.1, f"k_{s}.h{head}.f{f}\n{k[f]:+.2f}", color=LOOK_COLOR, size=11)
        axis.annotate("", xy=(x + cw / 2, rows["p"]), xytext=(x + cw / 2, rows["k"] + 1.1),
                      arrowprops={"arrowstyle": "-|>", "color": EDGE, "linewidth": 1.6})
        axis.text(x + cw / 2, (rows["q"] + 1.1 + rows["k"]) / 2, "x", fontsize=18, ha="center", va="center",
                  fontweight="bold")
        _cell(axis, x, rows["p"], cw, 1.1, f"f{f} x f{f}\n{products[f]:+.2f}", color="#e5e7eb", size=11)
        axis.annotate("", xy=((n * (cw + gap) - gap) / 2, rows["s"]), xytext=(x + cw / 2, rows["p"] + 1.1),
                      arrowprops={"arrowstyle": "-|>", "color": "#6b7280", "linewidth": 1.4})
        if f < n - 1:
            axis.text(x + cw + gap / 2, rows["p"] + 0.55, "+", fontsize=18, ha="center", va="center", fontweight="bold")
    width_total = n * (cw + gap) - gap
    _cell(axis, width_total / 2 - 4.2, rows["s"], 8.4, 1.2,
          f"score({a} -> {s}, head {head}) = {score:+.2f}", color=MIX_COLOR, size=13, bold=True, line=2.2)
    axis.text(width_total / 2, rows["s"] + 1.7, f"Word and head stay fixed; only the feature number (f0..f{n - 1}) changes. "
              f"Then the {n} products are added.", fontsize=12, ha="center", va="center", color="#374151")
    inset = axis.inset_axes([0.74, 0.1, 0.24, 0.5])
    count = len(tokens)
    inset.set_xlim(0, count)
    inset.set_ylim(count, 0)
    inset.set_aspect("equal")
    for i in range(count):
        for j in range(count):
            hit = i == asking and j == source
            inset.add_patch(Rectangle((j, i), 1, 1, facecolor=MIX_COLOR if hit else "white", edgecolor=EDGE,
                                      linewidth=2.5 if hit else 0.8))
    inset.set_xticks(np.arange(count) + 0.5)
    inset.set_xticklabels(tokens, rotation=60, fontsize=9)
    inset.set_yticks(np.arange(count) + 0.5)
    inset.set_yticklabels(tokens, fontsize=9)
    inset.xaxis.tick_top()
    inset.tick_params(length=0)
    inset.set_title(f"head {head}'s score table:\nthe score lands here", fontsize=11, pad=34)
    for spine in inset.spines.values():
        spine.set_visible(False)
    axis.set_title(f"One word-pair score = {n} matching products, added", fontsize=15, pad=6)
    plt.show()


def show_causal_mask(tokens: Sequence[str], allowed, asking: int, open_weights, masked_weights) -> None:
    """Draw which words each word may look at (causal), and one row's weights without and with the mask."""
    grid = _array(allowed).astype(bool)
    count = len(tokens)
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    left.set_xlim(0, count)
    left.set_ylim(count, 0)
    left.set_aspect("equal")
    for i in range(count):
        for j in range(count):
            _cell(left, j, i, 1, 1, "may look" if grid[i, j] else "blocked", color="#bbf7d0" if grid[i, j] else "#e5e7eb",
                  size=11 if grid[i, j] else 10.5, bold=grid[i, j], line=1.2)
    left.set_xticks(np.arange(count) + 0.5)
    left.set_xticklabels(tokens, fontsize=13)
    left.set_yticks(np.arange(count) + 0.5)
    left.set_yticklabels(tokens, fontsize=13)
    left.xaxis.tick_top()
    left.tick_params(length=0)
    left.set_xlabel("")
    left.set_title("Each row (asking word) may look at the\ncolumns marked green", fontsize=13, pad=40)
    for spine in left.spines.values():
        spine.set_visible(False)
    x = np.arange(count)
    open_w, masked_w = _array(open_weights), _array(masked_weights)
    right.bar(x - 0.2, open_w, 0.4, color="#9ca3af", label="no mask")
    right.bar(x + 0.2, masked_w, 0.4, color="#2a6f97", label="causal mask")
    right.set_xticks(x)
    right.set_xticklabels(tokens, fontsize=13)
    right.set_ylabel("attention weight", fontsize=13)
    right.set_ylim(0, max(open_w.max(), masked_w.max()) * 1.2)
    right.legend(fontsize=12)
    right.set_title(f"What '{tokens[asking]}' pays attention to", fontsize=13, pad=10)
    plt.tight_layout()
    plt.show()
