"""Part 1 pictures: the first attempt, whole vectors versus questions, shuffles, width spread, self-share, delivery."""

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch
from torch import Tensor

BLUE, AMBER, GREEN, RED, GREY = "#2a6f97", "#d97706", "#15803d", "#dc2626", "#9ca3af"
SOFT_BLUE, SOFT_AMBER, SOFT_GREEN = "#bfdbfe", "#fde68a", "#bbf7d0"


def familiar_sentence() -> tuple:
    """Build `the cat sat on the mat`: tokens, vocab, hand-made embeddings, look_up, word vectors, sizes, both averages."""
    tokens = ["the", "cat", "sat", "on", "the", "mat"]
    vocab = {"the": 0, "cat": 1, "sat": 2, "on": 3, "mat": 4}
    embeddings = torch.tensor([
        [0.05, 0.05, 0.05, 0.05],  # the
        [0.95, 0.75, 0.15, 0.10],  # cat
        [0.20, 0.20, 0.95, 0.70],  # sat
        [0.10, 0.10, 0.45, 0.35],  # on
        [0.90, 0.25, 0.10, 0.10],  # mat
    ])

    def look_up(words):
        return embeddings[[vocab[word] for word in words]]

    token_vectors = look_up(tokens)
    average = token_vectors.mean(dim=0)
    swapped_average = look_up(["the", "mat", "sat", "on", "the", "cat"]).mean(dim=0)
    return (tokens, vocab, embeddings, look_up, token_vectors, len(tokens),
            embeddings.shape[1], average, swapped_average)


def _numbers(values) -> np.ndarray:
    return np.asarray(values.detach().cpu() if isinstance(values, Tensor) else values, dtype=float)


def _box(axis: Axes, x: float, y: float, width: float, height: float, face: str,
         edge: str = "#6b7280", lw: float = 1.5) -> None:
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.08",
                                  facecolor=face, edgecolor=edge, linewidth=lw))


def show_first_attempt(tokens: Sequence[str], query_index: int, weights: Tensor,
                       old_row: Tensor, new_row: Tensor) -> None:
    """Draw the first attempt for one word: who it listens to, and how its word vector changes."""
    weights, old_row, new_row = map(_numbers, (weights, old_row, new_row))
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(19, 5.6),
                                               gridspec_kw={"width_ratios": [1.25, 1, 1.05]})
    count = len(tokens)
    ys = np.linspace(0.9, 0.1, count)
    left.set_xlim(0, 1)
    left.set_ylim(0, 1)
    left.axis("off")
    left.set_title(f"1. {tokens[query_index]} listens to every word", fontsize=16)
    left.scatter([0.1], [0.5], s=3200, color=AMBER, edgecolor="#92400e", zorder=3)
    left.text(0.1, 0.5, tokens[query_index], ha="center", va="center", fontsize=17, zorder=4)
    for y, token, weight in zip(ys, tokens, weights):
        left.annotate("", xy=(0.66, y), xytext=(0.2, 0.5),
                      arrowprops={"arrowstyle": "-|>", "lw": 1 + 22 * weight, "color": BLUE, "alpha": 0.55})
        _box(left, 0.68, y - 0.045, 0.16, 0.09, "#e5e7eb")
        left.text(0.76, y, token, ha="center", va="center", fontsize=15)
        left.text(0.9, y, f"{weight:.2f}", ha="left", va="center", fontsize=15, color=AMBER)
    left.text(0.9, 0.99, "weight", ha="left", va="center", fontsize=13, color=AMBER)

    features = np.arange(len(old_row))
    middle.bar(features - 0.2, old_row, 0.4, color=GREY, label=f"{tokens[query_index]} before")
    middle.bar(features + 0.2, new_row, 0.4, color=GREEN, label=f"{tokens[query_index]} after")
    middle.set_xticks(features, [f"slider {i}" for i in features], fontsize=13)
    middle.set_title("2. its new word vector is a weighted blend", fontsize=16)
    middle.set_ylabel("number in the word vector", fontsize=14)
    middle.legend(fontsize=13)
    middle.tick_params(axis="y", labelsize=13)

    right.axis("off")
    right.set_title("3. what 'first attempt' means", fontsize=16)
    lines = [
        ("Plain attention, as simply as possible:", "#111827", True),
        ("- every word reads every word, itself included", GREEN, False),
        ("- each word's ONE vector is used three ways:", RED, False),
        ("   to ask, to be matched, to be mixed in", RED, False),
        ("- nothing says who stands where", RED, False),
        ("", "#111827", False),
        ("Section 1.1 gives asking, matching and", "#111827", False),
        ("mixing-in their own views. Section 2 adds", "#111827", False),
        ("position.", "#111827", False),
    ]
    for index, (text, color, bold) in enumerate(lines):
        right.text(0.0, 0.93 - index * 0.1, text, fontsize=15, color=color,
                   fontweight="bold" if bold else "normal", va="center")
    plt.tight_layout()
    plt.show()


def show_question_label_message(tokens: Sequence[str], asker: int, target: int,
                                whole_row_weights: Tensor, question_label_weights: Tensor,
                                question: float, labels: Tensor) -> None:
    """Compare whole-row matching with question-versus-label matching for one asking word."""
    first, second = _numbers(whole_row_weights), _numbers(question_label_weights)
    labels = _numbers(labels)
    fig = plt.figure(figsize=(17, 8.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1])
    top = 0.34
    for column, (values, title, color) in enumerate([
        (first, "Whole vector against whole vector\n(the first attempt)", BLUE),
        (second, "One question against each label\n(what 1.1 builds)", GREEN),
    ]):
        axis = fig.add_subplot(grid[0, column])
        colors = [AMBER if index == target else color for index in range(len(tokens))]
        axis.bar(range(len(tokens)), values, color=colors)
        axis.set_xticks(range(len(tokens)), tokens, fontsize=15)
        axis.set_ylim(0, top)
        axis.set_ylabel(f"weight {tokens[asker]} gives", fontsize=14)
        axis.tick_params(axis="y", labelsize=13)
        for index, value in enumerate(values):
            axis.text(index, value + 0.008, f"{value:.2f}", ha="center", fontsize=13)
        biggest = tokens[int(values.argmax())]
        axis.set_title(f"{title}\n{tokens[asker]} -> {tokens[target]}: {values[target]:.2f}; biggest: {biggest}",
                       fontsize=15)

    cards = fig.add_subplot(grid[1, :])
    cards.set_xlim(0, 3)
    cards.set_ylim(0, 1)
    cards.axis("off")
    texts = [
        ("QUESTION", f"what {tokens[asker]} is asking:\n'is there something alive?'\n(the number {question:.2f})", SOFT_AMBER),
        ("LABEL", f"what each word shows about itself:\n'how alive am I?'\n({tokens[target]} {labels[target]:.2f}, "
                  f"{tokens[-1]} {labels[-1]:.2f}, {tokens[0]} {labels[0]:.2f})", SOFT_BLUE),
        ("MESSAGE", f"what a word hands over once it is\nchosen: its useful content, which\nneed not look like its label", SOFT_GREEN),
    ]
    for index, (name, body, face) in enumerate(texts):
        _box(cards, index + 0.05, 0.05, 0.9, 0.9, face)
        cards.text(index + 0.5, 0.78, name, ha="center", va="center", fontsize=17, fontweight="bold")
        cards.text(index + 0.5, 0.36, body, ha="center", va="center", fontsize=14)
    plt.tight_layout()
    plt.show()


def _row_box(axis: Axes, x: float, y: float, title: str, values: np.ndarray, face: str) -> None:
    _box(axis, x, y, 1.1, 1.0, face)
    axis.text(x + 0.55, y + 0.8, title, ha="center", va="center", fontsize=12, fontweight="bold")
    text = "  ".join(f"{v:.2f}" for v in values[:2]) + "\n" + "  ".join(f"{v:.2f}" for v in values[2:])
    axis.text(x + 0.55, y + 0.36, text, ha="center", va="center", fontsize=12)


def _lane(axis: Axes, y: float, steps: list[tuple[list[str], np.ndarray, list[str]]], labels: list[str],
          heading: str) -> None:
    axis.text(0, y + 1.35, heading, fontsize=16, fontweight="bold", va="center")
    group = 3.6
    for stage, (names, rows, faces) in enumerate(steps):
        for index, (name, row, face) in enumerate(zip(names, rows, faces)):
            _row_box(axis, stage * (group + 1.5) + index * 1.2, y, name, row, face)
        if stage < len(steps) - 1:
            start = stage * (group + 1.5) + group + 0.1
            axis.annotate("", xy=(start + 1.25, y + 0.5), xytext=(start, y + 0.5),
                          arrowprops={"arrowstyle": "-|>", "lw": 3, "color": "#374151"})
            axis.text(start + 0.62, y + 0.78, labels[stage], ha="center", fontsize=14, color="#374151")


def show_shuffle_equals_reorder(words: Sequence[str], rows: Tensor, order: Sequence[int],
                                attend: Callable[[Tensor], Tensor]) -> None:
    """Draw 'attend then shuffle' and 'shuffle then attend' side by side with the real numbers."""
    rows = _numbers(rows)
    order = list(order)
    attended = _numbers(attend(torch.tensor(rows, dtype=torch.float32)))
    shuffled_in = rows[order]
    shuffled_attended = _numbers(attend(torch.tensor(shuffled_in, dtype=torch.float32)))
    after_reorder = attended[order]
    in_faces = [SOFT_BLUE, SOFT_AMBER, SOFT_GREEN][:len(words)]
    out_faces = ["#93c5fd", "#fcd34d", "#86efac"][:len(words)]
    names = list(words)
    shuffled_names = [words[i] for i in order]
    new_names = [f"new {w}" for w in names]
    lane_a = [(names, rows, in_faces), (new_names, attended, out_faces),
              ([f"new {w}" for w in shuffled_names], after_reorder, [out_faces[i] for i in order])]
    lane_b = [(names, rows, in_faces), (shuffled_names, shuffled_in, [in_faces[i] for i in order]),
              ([f"new {w}" for w in shuffled_names], shuffled_attended, [out_faces[i] for i in order])]
    fig, axis = plt.subplots(figsize=(19, 7.4))
    axis.set_xlim(-0.2, 3 * 3.6 + 2 * 1.5 + 0.4)
    axis.set_ylim(-0.3, 5.3)
    axis.axis("off")
    _lane(axis, 3.4, lane_a, ["attend", "shuffle the words"], "A. Attend first, then shuffle the answers")
    _lane(axis, 0.5, lane_b, ["shuffle the words", "attend"], "B. Shuffle the words first, then attend")
    gap = float(np.abs(after_reorder - shuffled_attended).max())
    right = 2 * (3.6 + 1.5)
    verdict = "identical to 6 decimals" if gap < 1e-6 else f"different by {gap:.6f}"
    axis.text(right + 1.8, 2.45, f"Same numbers at the end:\nthe two last results are\n{verdict}",
              ha="center", va="center", fontsize=14, color=GREEN, fontweight="bold")
    plt.tight_layout()
    plt.show()


def show_width_spread(widths: Sequence[int], scores: Sequence[Tensor], raw_weights: Sequence[Tensor],
                      scaled_weights: Sequence[Tensor], average_top_raw: Sequence[float],
                      average_top_scaled: Sequence[float]) -> None:
    """Draw 12 key scores per vector width, and their softmax weights without and with the square-root fix."""
    count = len(widths)
    fig, axes = plt.subplots(3, count, figsize=(4.4 * count, 11.5))
    limit = max(float(np.abs(_numbers(s)).max()) for s in scores) * 1.15
    for column, width in enumerate(widths):
        score, raw, scaled = map(_numbers, (scores[column], raw_weights[column], scaled_weights[column]))
        dots = axes[0, column]
        dots.scatter(np.zeros(len(score)) + np.linspace(-0.12, 0.12, len(score)), score, s=90, color=BLUE)
        dots.axhline(0, color=GREY, lw=1)
        dots.set_ylim(-limit, limit)
        dots.set_xlim(-0.6, 0.6)
        dots.set_xticks([])
        dots.set_title(f"width {width}\nscore spread {score.max() - score.min():.1f}", fontsize=16)
        for axis, weights, color, label in [(axes[1, column], raw, RED, "no scaling"),
                                            (axes[2, column], scaled, GREEN, "divide by sqrt(width)")]:
            colors = [color if index == int(weights.argmax()) else GREY for index in range(len(weights))]
            axis.bar(range(len(weights)), weights, color=colors)
            axis.set_ylim(0, 1.05)
            axis.set_xticks([])
            axis.text(0.5, 0.93, f"top weight {weights.max():.2f}", transform=axis.transAxes,
                      ha="center", va="top", fontsize=15, fontweight="bold", color=color)
            axis.tick_params(axis="y", labelsize=12)
            if column == 0:
                axis.set_ylabel(f"weights: {label}", fontsize=14)
        dots.tick_params(axis="y", labelsize=12)
        if column == 0:
            dots.set_ylabel("raw score of each of 12 keys", fontsize=14)
    summary = "   |   ".join(f"width {w}: {r:.2f} -> {s:.2f}" for w, r, s in
                             zip(widths, average_top_raw, average_top_scaled))
    fig.suptitle("Same random numbers, using more and more of each vector. "
                 f"Average top weight over many draws, no scaling -> scaled:\n{summary}", fontsize=15)
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    plt.show()


def show_self_share(tokens: Sequence[str], weights: Tensor) -> None:
    """Draw, for each word, how much of its new word vector comes from itself and how much from the others."""
    own = _numbers(weights.diagonal())
    fig, axis = plt.subplots(figsize=(12, 5.2))
    positions = np.arange(len(tokens))[::-1]
    axis.barh(positions, own, color=AMBER, label="kept from itself")
    axis.barh(positions, 1 - own, left=own, color=SOFT_BLUE, label="borrowed from the other words")
    axis.axvline(1 / len(tokens), color="#111827", ls="--", lw=2, label=f"equal share (1/{len(tokens)})")
    for y, value in zip(positions, own):
        axis.text(value / 2, y, f"{value:.2f}", ha="center", va="center", fontsize=15, fontweight="bold")
    axis.set_yticks(positions, tokens, fontsize=16)
    axis.set_xlim(0, 1)
    axis.set_xlabel("share of the new word vector", fontsize=14)
    axis.set_title("How much does each word keep of itself?", fontsize=17)
    axis.legend(fontsize=13, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    axis.tick_params(axis="x", labelsize=13)
    plt.tight_layout()
    plt.show()


def show_value_delivery(tokens: Sequence[str], query_index: int, weights: Tensor,
                        raw_blend: Tensor, value_blend: Tensor) -> None:
    """Draw one word's routing weights, then what it receives from raw rows versus from V rows."""
    weights, raw_blend, value_blend = map(_numbers, (weights, raw_blend, value_blend))
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.8), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    word = tokens[query_index]
    axes[0].bar(range(len(tokens)), weights, color=BLUE)
    axes[0].set_xticks(range(len(tokens)), tokens, fontsize=14)
    axes[0].set_title(f"The same routes\n(weights {word} gives)", fontsize=15)
    limit = max(np.abs(raw_blend).max(), np.abs(value_blend).max()) * 1.2
    for axis, values, color, title in [
        (axes[1], raw_blend, GREY, f"{word} receives if words\nhand over their raw rows"),
        (axes[2], value_blend, GREEN, f"{word} receives if words\nhand over their V rows"),
    ]:
        axis.bar(range(len(values)), values, color=color)
        axis.axhline(0, color="#111827", lw=1)
        axis.set_ylim(-limit, limit)
        axis.set_xticks(range(len(values)), [f"slot {i}" for i in range(len(values))], fontsize=12)
        axis.set_title(title, fontsize=15)
    axes[1].set_ylabel("number received", fontsize=14)
    for axis in axes:
        axis.tick_params(axis="y", labelsize=12)
    plt.tight_layout()
    plt.show()
