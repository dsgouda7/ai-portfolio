"""Pictures for Part 2, Sections 4 and 6: the piece map, what each wiring hands over, padding masks, grading."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

PART_COLORS = {3: "#2a6f97", 4: "#15803d", 5: "#d97706"}
INK = "#1f2937"
GREY = "#d1d5db"
PIECE_FILL = {"embed": "#e0e7ff", "attn": "#fde68a", "ffn": "#bbf7d0", "norm": "#e5e7eb", "head": "#fecaca", "memo": "#ddd6fe"}


def _box(ax: Axes, x: float, y: float, w: float, h: float, text: str = "", fill: str = "white", edge: str = INK,
         size: float = 11, weight: str = "normal", dashed: bool = False, color: str = INK, lw: float = 1.6) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=edge, lw=lw,
                                ls="--" if dashed else "-"))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight, color=color)


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], rad: float = 0.0, color: str = INK,
           lw: float = 1.8, dashed: bool = False) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", ls="--" if dashed else "-"))


def _glyph(ax: Axes, x: float, y: float, rows: int, cols: int, lit, cell: float = 0.2, color: str = "#2a6f97") -> None:
    for r in range(rows):
        for c in range(cols):
            on = bool(lit(r, c))
            ax.add_patch(Rectangle((x + c * cell, y + (rows - 1 - r) * cell), cell, cell, fc=color if on else "white",
                                   ec="#6b7280", lw=0.8))


def _tag(ax: Axes, x: float, y: float, part: int) -> None:
    ax.add_patch(Circle((x, y), 0.21, fc=PART_COLORS[part], ec="white", lw=1.2, zorder=5))
    ax.text(x, y, str(part), ha="center", va="center", fontsize=10.5, fontweight="bold", color="white", zorder=6)


def _sublayer(ax: Axes, cx: float, y: float, title: str, label: str, fill: str, glyph, parts: Sequence[int]) -> None:
    """One residual sub-layer: norm, the piece, then add back onto the kept word vector."""
    half = 2.7
    ax.add_patch(FancyBboxPatch((cx - half, y), 2 * half, 2.1, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#f9fafb",
                                ec=GREY, lw=1.2))
    ax.text(cx - half + 0.15, y + 1.8, title, fontsize=10.5, fontweight="bold", color=INK, va="center")
    for k, part in enumerate(sorted(parts, reverse=True)):
        _tag(ax, cx + half - 0.3 - 0.5 * k, y + 1.8, part)
    mid = y + 0.82
    _box(ax, cx - half + 0.15, mid - 0.4, 0.85, 0.8, "norm", PIECE_FILL["norm"], size=10.5)
    _arrow(ax, (cx - half + 1.0, mid), (cx - half + 1.2, mid), lw=1.3)
    left = cx - half + 1.2
    _box(ax, left, mid - 0.55, 3.1, 1.1, "", fill)
    ax.text(left + 1.0, mid, label, ha="center", va="center", fontsize=9.6)
    if glyph is not None:
        glyph(left + 2.25, mid - 0.3)
    _arrow(ax, (left + 3.1, mid), (cx + half - 0.62, mid), lw=1.3)
    ax.add_patch(Circle((cx + half - 0.4, mid), 0.22, fc="white", ec=INK, lw=1.5, zorder=4))
    ax.text(cx + half - 0.4, mid - 0.02, "+", ha="center", va="center", fontsize=14, fontweight="bold", zorder=5)
    ax.plot([cx - half + 0.05, cx - half + 0.05, cx + half - 0.4, cx + half - 0.4], [mid, y + 0.15, y + 0.15, mid - 0.22],
            color="#6b7280", lw=1.3, ls=":")


def show_transformer_pieces_map() -> None:
    """Draw every piece of an encoder, a decoder and the whole Transformer, tagged with the Part that uses it."""
    fig, ax = plt.subplots(figsize=(14, 13))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 15)
    ax.axis("off")
    enc, dec = 4.0, 12.0

    ax.text(8, 14.55, "Every piece of a Transformer, bottom to top", ha="center", fontsize=16, fontweight="bold")
    ax.text(0.3, 13.55, "Numbered dots = which Part uses the piece", fontsize=11.5, fontweight="bold", va="center")
    for k, (part, text) in enumerate([(3, "encoder-only reader"), (4, "decoder-only writer"), (5, "encoder + decoder")]):
        _tag(ax, 0.5, 12.85 - 0.55 * k, part)
        ax.text(0.85, 12.85 - 0.55 * k, f"Part {part}: {text}", fontsize=11, va="center")
    ax.text(4.9, 12.6, "Dotted line = the word vector is kept and\nthe piece's result is added back onto it (+)", fontsize=10, color="#6b7280", va="center")

    for cx, words, name, parts in [(enc, "the   cat   sat", "source words", (3, 5)), (dec, "<BOS>   on   the", "target words so far", (4, 5))]:
        ax.text(cx, 0.9, words, ha="center", va="center", fontsize=13, fontweight="bold")
        ax.text(cx, 0.35, name, ha="center", va="center", fontsize=10.5, color="#6b7280")
        _arrow(ax, (cx, 1.15), (cx, 1.55))
        _box(ax, cx - 2.7, 1.55, 5.4, 0.9, "Token embedding\nword ID -> a word vector", PIECE_FILL["embed"], size=10.5)
        for k, part in enumerate(sorted(parts, reverse=True)):
            _tag(ax, cx + 2.4 - 0.5 * k, 2.0, part)
        _arrow(ax, (cx, 2.45), (cx, 2.85))

    full = lambda x, y: _glyph(ax, x, y, 3, 3, lambda r, c: True)
    tri = lambda x, y: _glyph(ax, x, y, 3, 3, lambda r, c: c <= r, color="#15803d")
    cross = lambda x, y: _glyph(ax, x, y, 3, 4, lambda r, c: True, cell=0.17, color="#d97706")

    ax.add_patch(FancyBboxPatch((enc - 2.95, 2.85), 5.9, 5.0, boxstyle="round,pad=0.02,rounding_size=0.15", fc="none", ec=PART_COLORS[3], lw=2, ls="--"))
    ax.text(enc - 2.85, 8.0, "Encoder layer (x N)", fontsize=11.5, fontweight="bold", color=PART_COLORS[3], va="center")
    _sublayer(ax, enc, 3.0, "1. Gather", "Self-attention\nlooks both ways", PIECE_FILL["attn"], full, (3, 5))
    _sublayer(ax, enc, 5.3, "2. Refine", "Feed-forward\nnetwork (FFN)", PIECE_FILL["ffn"], None, (3, 5))

    ax.add_patch(FancyBboxPatch((dec - 2.95, 2.85), 5.9, 7.4, boxstyle="round,pad=0.02,rounding_size=0.15", fc="none", ec=PART_COLORS[4], lw=2, ls="--"))
    ax.text(dec - 2.85, 10.4, "Decoder layer (x N)", fontsize=11.5, fontweight="bold", color=PART_COLORS[4], va="center")
    _sublayer(ax, dec, 3.0, "1. Gather from the past", "Causal self-attention\nlooks left only", PIECE_FILL["attn"], tri, (4, 5))
    _sublayer(ax, dec, 5.3, "2. Read the source", "Cross-attention\nreads the memory", PIECE_FILL["attn"], cross, (5,))
    _sublayer(ax, dec, 7.6, "3. Refine", "Feed-forward\nnetwork (FFN)", PIECE_FILL["ffn"], None, (4, 5))

    _box(ax, enc - 2.7, 8.7, 5.4, 0.95, "Encoder output ('memory'):\none context-aware vector per source word", PIECE_FILL["memo"], size=10)
    _arrow(ax, (enc, 7.9), (enc, 8.65))
    ax.plot([enc + 2.7, 8.0, 8.0], [9.2, 9.2, 6.35], color=PART_COLORS[5], lw=2.2)
    _arrow(ax, (8.0, 6.35), (dec - 2.72, 6.35), color=PART_COLORS[5], lw=2.2)
    ax.text(8.0, 7.9, "memory goes\nto every\ndecoder layer", fontsize=9.5, color=PART_COLORS[5], ha="center", va="center", fontweight="bold",
            bbox={"boxstyle": "square,pad=0.2", "fc": "white", "ec": "none"})
    _arrow(ax, (enc, 9.65), (enc, 10.4), dashed=True, color=PART_COLORS[3])
    _box(ax, enc - 2.7, 10.4, 5.4, 1.1, "Task head (Part 3):\nscores for hidden words, or one label", PIECE_FILL["head"], size=10, dashed=True, edge=PART_COLORS[3])
    _tag(ax, enc + 2.4, 11.7, 3)

    _arrow(ax, (dec, 10.25), (dec, 10.7))
    _box(ax, dec - 2.7, 10.7, 5.4, 0.7, "Final norm", PIECE_FILL["norm"], size=10.5)
    _arrow(ax, (dec, 11.4), (dec, 11.8))
    _box(ax, dec - 2.7, 11.8, 5.4, 0.8, "Output head\nvector of 16 -> one score per vocabulary word", PIECE_FILL["head"], size=10)
    _arrow(ax, (dec, 12.6), (dec, 13.0))
    _box(ax, dec - 2.7, 13.0, 5.4, 0.9, "Next-word scores,\none list per target position", "white", size=10.5, weight="bold")
    for k, part in enumerate((5, 4)):
        _tag(ax, dec + 2.4 - 0.5 * k, 11.1, part)
    plt.show()


def _chips(ax: Axes, x: float, ytop: float, labels: Sequence[str], width: float, fill: str, edge: str = INK, size: float = 10.5,
           pitch: float = 0.5, height: float = 0.42, bold: bool = False) -> list[float]:
    centres = []
    for i, label in enumerate(labels):
        y = ytop - (i + 1) * pitch
        _box(ax, x, y, width, height, label, fill, edge, size=size, weight="bold" if bold else "normal", lw=1.2)
        centres.append(y + height / 2)
    return centres


def _score_cells(ax: Axes, x: float, ytop: float, scores: np.ndarray, answers: Sequence[int], vocab: Sequence[str],
                 width: float = 3.0, pitch: float = 0.5, height: float = 0.42, label_col: bool = True) -> None:
    rows, cols = scores.shape
    cell_w = width / cols
    limit = float(np.abs(scores).max())
    cmap = plt.get_cmap("RdBu_r")
    for r in range(rows):
        y = ytop - (r + 1) * pitch
        for c in range(cols):
            ax.add_patch(Rectangle((x + c * cell_w, y), cell_w, height, fc=cmap(0.5 + 0.5 * scores[r, c] / limit), ec="white", lw=0.8))
        if answers[r] >= 0:
            ax.add_patch(Rectangle((x + answers[r] * cell_w, y), cell_w, height, fc="none", ec="#15803d", lw=2.4, zorder=4))
    if label_col:
        for c, word in enumerate(vocab):
            ax.text(x + (c + 0.5) * cell_w, ytop + 0.06, word, rotation=60, ha="left", va="bottom", fontsize=9)


def _wiring_axes(title: str, height: float, width: float = 16.0) -> Axes:
    fig, ax = plt.subplots(figsize=(width, height * 0.95))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, height)
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", loc="left")
    return ax


def show_what_each_wiring_produces(encoder_only: dict, decoder_only: dict, encoder_decoder: dict, vocab: Sequence[str]) -> None:
    """Draw, for each wiring, the words that go in, the word vectors the layers hand over, and what the head finally scores."""
    e, d, x = encoder_only, decoder_only, encoder_decoder

    ax = _wiring_axes("Encoder-only: N words in, N context-aware word vectors out, then a small task head", 5.0)
    centres = _chips(ax, 0.3, 4.0, e["words"], 1.7, "#e0e7ff", bold=True)
    ax.text(1.15, 4.15, "words in", ha="center", fontsize=11, color="#6b7280")
    _box(ax, 3.0, 0.9, 5.6, 2.2, "Encoder layers\nevery word looks at every word,\non both sides", PIECE_FILL["attn"], size=12.5)
    _arrow(ax, (2.1, 2.0), (3.0, 2.0))
    _arrow(ax, (8.6, 2.0), (9.2, 2.0))
    _chips(ax, 9.2, 4.0, [f"{w} + its context" for w in e["words"]], 2.1, PIECE_FILL["memo"], size=9.6)
    ax.text(10.25, 4.15, f"{e['rows']} word vectors out, {e['width']} numbers each", ha="center", fontsize=11, color="#6b7280")
    _arrow(ax, (11.3, 2.0), (11.7, 2.0))
    _box(ax, 11.7, 1.4, 1.1, 1.2, "Task\nhead", PIECE_FILL["head"], size=11)
    _arrow(ax, (12.8, 2.3), (13.2, 3.0))
    _arrow(ax, (12.8, 1.7), (13.2, 1.0))
    _box(ax, 13.2, 2.55, 2.7, 1.0, "a score per vocabulary\nword at hidden words", "white", size=9.6)
    _box(ax, 13.2, 0.5, 2.7, 1.0, "or: one label for the\nwhole sentence", "white", size=9.6)
    ax.text(0.3, 0.25, f"measured: input {e['in_shape']} -> encoder output {e['out_shape']}   (same number of positions in and out)",
            fontsize=11, color=INK)
    plt.show()

    ax = _wiring_axes("Decoder-only: the words so far in, next-word scores out (at every position)", 6.0)
    centres = _chips(ax, 0.3, 4.4, d["words"], 1.7, "#e0e7ff", bold=True)
    ax.text(1.15, 4.55, "words so far", ha="center", fontsize=11, color="#6b7280")
    _box(ax, 3.0, 1.0, 5.6, 2.4, "Decoder layers\neach word looks only at itself\nand earlier words", PIECE_FILL["attn"], size=12.5)
    _arrow(ax, (2.1, 2.2), (3.0, 2.2))
    _arrow(ax, (8.6, 2.2), (9.2, 2.2))
    _chips(ax, 9.2, 4.4, [f"vector of {d['width']}"] * len(d["words"]), 1.7, PIECE_FILL["memo"], size=10)
    _arrow(ax, (10.9, 2.2), (11.2, 2.2))
    _box(ax, 11.2, 1.7, 1.1, 1.0, "Output\nhead", PIECE_FILL["head"], size=10.5)
    _arrow(ax, (12.3, 2.2), (12.9, 2.2))
    _score_cells(ax, 12.9, 4.4, d["scores"], d["answer_ids"], vocab)
    ax.text(14.4, 5.55, "scores for every vocabulary word", ha="center", fontsize=10.5, color="#6b7280")
    ax.annotate("generation reads only\nthis last row of scores", xy=(12.9, 4.4 - len(d["words"]) * 0.5 + 0.2), xytext=(9.3, 0.7),
                fontsize=10.5, color=PART_COLORS[4], arrowprops={"arrowstyle": "-|>", "color": PART_COLORS[4], "lw": 1.8, "connectionstyle": "arc3,rad=-0.25"})
    ax.text(0.3, 0.3, f"measured: input {d['in_shape']} -> scores {d['out_shape']}.   Green box = the right answer for training "
                      f"({' '.join(d['answers'])}): the input shifted one step", fontsize=10.5, color=INK)
    plt.show()

    ax = _wiring_axes("Encoder-decoder: encoder memory + target so far in, next-word scores out", 7.6)
    ax.text(0.3, 6.55, "READ", fontsize=11, fontweight="bold", color=PART_COLORS[3])
    _chips(ax, 0.3, 6.4, x["source"], 1.7, "#e0e7ff", bold=True)
    _box(ax, 3.0, 5.0, 3.3, 1.3, "Encoder layers\nevery source word looks\nat every source word", PIECE_FILL["attn"], size=10.5)
    _arrow(ax, (2.1, 5.65), (3.0, 5.65))
    _arrow(ax, (6.3, 5.65), (6.9, 5.65))
    _chips(ax, 6.9, 6.4, [f"{w} + its context" for w in x["source"]], 2.1, PIECE_FILL["memo"], size=9.6)
    ax.text(7.95, 6.55, f"memory: {x['memory_rows']} word vectors", ha="center", fontsize=11, fontweight="bold", color="#6b7280")
    ax.text(0.3, 3.15, "WRITE", fontsize=11, fontweight="bold", color=PART_COLORS[4])
    _chips(ax, 0.3, 3.0, x["target_in"], 1.7, "#e0e7ff", bold=True)
    _box(ax, 3.0, 0.85, 5.6, 1.4, "Decoder layers\nlook at earlier target words (causal), and\nread the memory (cross-attention)", PIECE_FILL["attn"], size=10.5)
    _arrow(ax, (2.1, 1.55), (3.0, 1.55))
    _arrow(ax, (7.95, 4.9), (7.95, 2.3), color=PART_COLORS[5], lw=2.4)
    ax.text(8.1, 3.55, "memory is read by\nevery decoder layer", fontsize=10, color=PART_COLORS[5], fontweight="bold", va="center")
    _arrow(ax, (8.6, 1.55), (9.2, 1.55))
    _chips(ax, 9.2, 3.0, [f"vector of {x['width']}"] * len(x["target_in"]), 1.7, PIECE_FILL["memo"], size=10)
    _arrow(ax, (10.9, 1.55), (11.2, 1.55))
    _box(ax, 11.2, 1.05, 1.1, 1.0, "Output\nhead", PIECE_FILL["head"], size=10.5)
    _arrow(ax, (12.3, 1.55), (12.9, 1.55))
    _score_cells(ax, 12.9, 3.0, x["scores"], x["answer_ids"], vocab)
    ax.text(14.4, 4.15, "scores for every vocabulary word", ha="center", fontsize=10.5, color="#6b7280")
    ax.text(0.3, 0.2, f"measured: source {x['source_shape']} + target so far {x['target_shape']} -> memory {x['memory_shape']}, scores {x['out_shape']}.   "
                      f"Green box = right answer ({' '.join(x['answers'])}); the source words are never scored", fontsize=10.5, color=INK)
    plt.show()


def show_padding_masks(sentences: Sequence[Sequence[str]], keep: np.ndarray, pad_label: str = "<PAD>",
                       averages: dict | None = None) -> None:
    """Draw a padded batch, then the three jobs a padding mask does: attention, loss, averages."""
    keep = np.asarray(keep, dtype=bool)
    rows, width = keep.shape
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6), gridspec_kw={"hspace": 0.3, "wspace": 0.2})

    ax = axes[0, 0]
    ax.set_title("A batch must be a rectangle", fontsize=14, fontweight="bold", loc="left")
    for r in range(rows):
        for c in range(width):
            real = keep[r, c]
            word = sentences[r][c] if real else pad_label
            ax.add_patch(Rectangle((c, rows - 1 - r), 0.94, 0.86, fc="#bfdbfe" if real else "#e5e7eb", ec="#6b7280" if real else "#9ca3af",
                                   hatch=None if real else "///", lw=1))
            ax.text(c + 0.47, rows - 1 - r + 0.43, word, ha="center", va="center", fontsize=11, color=INK if real else "#6b7280")
        ax.text(-0.15, rows - 1 - r + 0.43, f"sentence {r + 1}", ha="right", va="center", fontsize=11)
    ax.set_xlim(-1.9, width)
    ax.set_ylim(-1.0, rows + 0.1)
    ax.text(width / 2, -0.55, "blue = real word (mask True), grey = filler (mask False)", ha="center", fontsize=11)
    ax.axis("off")

    ax = axes[0, 1]
    short = int(keep[0].sum())
    ax.set_title("Job 1: attention may not read filler", fontsize=14, fontweight="bold", loc="left")
    for r in range(width):
        for c in range(width):
            ok = keep[0, c]
            ax.add_patch(Rectangle((c, width - 1 - r), 0.94, 0.94, fc="#2a6f97" if ok else "#e5e7eb", ec="white"))
    labels = [sentences[0][i] if keep[0, i] else pad_label for i in range(width)]
    for i, label in enumerate(labels):
        ax.text(i + 0.47, width + 0.15, label, ha="center", va="bottom", fontsize=9.5, rotation=40 if label == pad_label else 0)
        ax.text(-0.15, width - 1 - i + 0.47, label, ha="right", va="center", fontsize=9.5)
    ax.set_xlim(-1.4, width + 0.2)
    ax.set_ylim(-1.0, width + 1.1)
    ax.text(width / 2, -0.6, f"sentence 1: every row skips the {width - short} filler columns", ha="center", fontsize=11)
    ax.axis("off")

    ax = axes[1, 0]
    ax.set_title("Job 2: the loss skips filler answers", fontsize=14, fontweight="bold", loc="left")
    answers = [sentences[0][i] if keep[0, i] else pad_label for i in range(width)]
    for c in range(width):
        ax.add_patch(Rectangle((c, 0.4), 0.94, 0.9, fc="#bbf7d0" if keep[0, c] else "#e5e7eb", ec="#6b7280", hatch=None if keep[0, c] else "///"))
        ax.text(c + 0.47, 0.85, answers[c], ha="center", va="center", fontsize=11, color=INK if keep[0, c] else "#6b7280")
        ax.text(c + 0.47, 0.12, "graded" if keep[0, c] else "skipped", ha="center", va="center", fontsize=9.5,
                color="#15803d" if keep[0, c] else "#6b7280")
    ax.text(0, 1.5, "the answer the model should give at each position of sentence 1", fontsize=11)
    ax.set_xlim(-0.2, width)
    ax.set_ylim(-0.3, 2.0)
    ax.axis("off")

    ax = axes[1, 1]
    ax.set_title("Job 3: averages divide by real words only", fontsize=14, fontweight="bold", loc="left")
    if averages is not None:
        names = ["average over\nreal words only", f"average over all {width}\nslots (wrong)"]
        values = [averages["real_only"], averages["with_padding"]]
        bars = ax.bar(names, values, color=["#15803d", "#dc2626"], width=0.5)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.03 * max(values), f"{value:.2f}", ha="center", fontsize=12, fontweight="bold")
        ax.set_ylabel("length of the sentence's average vector", fontsize=11)
        ax.set_ylim(0, max(values) * 1.25)
        ax.tick_params(labelsize=11)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    plt.show()


def show_what_is_graded(rows: Sequence[dict], steps: Sequence[str]) -> None:
    """Draw the shared loss steps once, then which positions each wiring grades and the penalty at each."""
    fig = plt.figure(figsize=(16, 9.4))
    top = fig.add_axes([0.02, 0.8, 0.96, 0.17])
    top.set_xlim(-0.2, 16)
    top.set_ylim(0, 2)
    top.axis("off")
    top.text(0, 1.85, "The same mechanics for every wiring", fontsize=14, fontweight="bold", va="center")
    n = len(steps)
    step_w = 15.2 / n - 0.35
    for i, text in enumerate(steps):
        x = i * (step_w + 0.35)
        _box(top, x, 0.1, step_w, 1.25, text, PIECE_FILL["attn"] if i < n - 2 else PIECE_FILL["ffn"], size=10.2)
        if i < n - 1:
            _arrow(top, (x + step_w, 0.72), (x + step_w + 0.35, 0.72), lw=1.5)

    ax = fig.add_axes([0.02, 0.01, 0.96, 0.77])
    ax.set_xlim(-0.2, 16)
    ax.set_ylim(-0.8, 6.9)
    ax.axis("off")
    ax.text(0, 6.7, "What differs: which positions are graded, and the right answer (number = penalty at that position)",
            fontsize=12.5, fontweight="bold", va="center")
    cmap = plt.get_cmap("Reds")
    top_value = max(v for r in rows for v in r["penalties"] if not np.isnan(v)) * 1.25
    y = 5.0
    for row in rows:
        ax.text(0, y + 1.3, row["name"], fontsize=12.5, fontweight="bold", color=row["color"], va="center")
        ax.text(0, y + 0.92, row["asks"], fontsize=10.5, color="#6b7280", va="center")
        for i, (inp, ans, pen) in enumerate(zip(row["inputs"], row["answers"], row["penalties"])):
            x = 0.2 + i * 1.5
            graded = not np.isnan(pen)
            ax.add_patch(Rectangle((x, y - 0.55), 1.4, 0.72, fc=cmap(0.12 + 0.75 * pen / top_value) if graded else "#e5e7eb",
                                   ec="#6b7280", hatch=None if graded else "///", lw=1))
            ax.text(x + 0.7, y - 0.19, f"{pen:.2f}" if graded else "skipped", ha="center", va="center", fontsize=11.5,
                    fontweight="bold" if graded else "normal", color=INK if graded else "#6b7280",
                    bbox=None if graded else {"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"})
            ax.text(x + 0.7, y + 0.4, inp, ha="center", va="center", fontsize=10.5)
            ax.text(x + 0.7, y - 0.78, f"answer: {ans}" if graded else "no answer", ha="center", va="center", fontsize=9.2, color="#6b7280")
        count = int(np.sum(~np.isnan(row["penalties"])))
        ax.text(0.2 + len(row["inputs"]) * 1.5 + 0.3, y - 0.1, f"loss = mean of the {count} graded = {row['loss']:.2f}", fontsize=12, fontweight="bold", va="center")
        y -= 2.4
    plt.show()
