"""Part 3 introduction figures: why an encoder learns from hidden words before labels."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch

LABEL_COLORS = ("#2a6f97", "#d97706")
TOPIC_MARKERS = ("o", "s", "^")


def _box(axis: Axes, x: float, y: float, width: float, height: float, text: str, color: str) -> None:
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.03",
                                  facecolor=color, edgecolor="#374151", linewidth=1.5))
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=13)


def _arrow(axis: Axes, x_from: float, x_to: float, y: float) -> None:
    axis.annotate("", xy=(x_to, y), xytext=(x_from, y),
                  arrowprops={"arrowstyle": "-|>", "linewidth": 2, "color": "#374151"})


def _lane(axis: Axes, y: float, title: str, texts: Sequence[str], colors: Sequence[str], note: str) -> None:
    axis.text(0.0, y + 1.95, title, fontsize=15, fontweight="bold", va="center")
    x_positions = (0.0, 4.2, 8.4, 12.6)
    widths = (3.4, 3.0, 3.0, 3.0)
    for x, width, text, color in zip(x_positions, widths, texts, colors):
        _box(axis, x, y, width, 1.3, text, color)
    for left, right in zip(range(3), range(1, 4)):
        _arrow(axis, x_positions[left] + widths[left] + 0.1, x_positions[right] - 0.1, y + 0.65)
    axis.text(0.0, y - 0.55, note, fontsize=12.5, va="center", color="#1f2937")


def plot_two_routes(words: Sequence[str], hidden_index: int) -> None:
    """Draw route A (labels first) next to route B (hide a word first) and the step that follows B."""
    shown = " ".join("[?]" if i == hidden_index else w for i, w in enumerate(words))
    plain = " ".join(words)
    answer = words[hidden_index]
    fig, axis = plt.subplots(figsize=(14, 9.2))
    grey, blue, green, orange = "#e5e7eb", "#dbeafe", "#dcfce7", "#fde68a"
    _lane(axis, 7.6, "Route A: show it the label from the start",
          [f"{plain}", "encoder", "small layer", "label A or B?"], [grey, blue, grey, orange],
          "Answer key: a person must write one label per text. It asks for one fact per text,\n"
          "so the encoder is only paid for whatever makes that one call easy.")
    _lane(axis, 3.9, "Route B, step 1: hide a word, guess it back (no labels)",
          [shown, "encoder", "guessing layer", f"'{answer}'?"], [grey, blue, grey, green],
          "Answer key: the text itself. Every word of every text is a free question, and the guess\n"
          "is one word out of the whole vocabulary, so a rich description of the context is needed.")
    _lane(axis, 0.2, "Route B, step 2: your job, with only a few labels",
          [f"{plain}", "same encoder\n(kept from step 1)", "small new layer", "label A or B?"], [grey, green, grey, orange],
          "Either freeze the encoder and train only the small layer, or fine-tune everything gently.")
    axis.set_xlim(-0.4, 16.2)
    axis.set_ylim(-1.2, 10.3)
    axis.axis("off")
    plt.suptitle("Two ways to teach an encoder", fontsize=17, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_pushed_towards(start: np.ndarray, label_end: np.ndarray, meaning_end: np.ndarray,
                        label_ids: Sequence[int], topic_ids: Sequence[int],
                        topic_names: Sequence[str]) -> None:
    """Draw a schematic of where word vectors end up with label-only training versus hidden-word training."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), sharex=True, sharey=True)
    panels = (
        (axes[0], label_end, "Label-only training:\nword vectors are pulled toward the label's answer"),
        (axes[1], meaning_end, "Hidden-word training:\nword vectors are organised by meaning and context"),
    )
    for axis, end, title in panels:
        for index in range(len(end)):
            axis.annotate("", xy=end[index], xytext=start[index],
                          arrowprops={"arrowstyle": "->", "color": "#9ca3af", "linewidth": 0.8,
                                      "alpha": 0.35, "shrinkA": 2, "shrinkB": 8})
            axis.scatter(*end[index], s=170, marker=TOPIC_MARKERS[topic_ids[index]],
                         color=LABEL_COLORS[label_ids[index]], edgecolor="black", zorder=3)
        axis.scatter(start[:, 0], start[:, 1], s=30, color="#d1d5db", zorder=2)
        axis.set_title(title, fontsize=15)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlim(-3.4, 3.4)
        axis.set_ylim(-2.4, 2.4)
    axes[0].axvline(0, color="#6b7280", linestyle="--")
    axes[0].text(0.08, -2.25, "the label layer's dividing line", fontsize=12, color="#374151")
    axes[0].text(0, 1.95, "the topic differences are squeezed away", fontsize=12,
                 ha="center", color="#7f1d1d")
    axes[1].axhline(0, color="#6b7280", linestyle="--")
    axes[1].text(-3.3, 0.08, "a small layer trained later can draw this line", fontsize=12, color="#374151")
    for topic, name in enumerate(topic_names):
        centre = meaning_end[np.array(topic_ids) == topic].mean(axis=0)
        axes[1].text(centre[0], -2.25, name, fontsize=13, ha="center", fontweight="bold")
    handles = [plt.Line2D([], [], marker=TOPIC_MARKERS[t], linestyle="", markersize=11,
                          markerfacecolor="white", markeredgecolor="black", label=n)
               for t, n in enumerate(topic_names)]
    handles += [plt.Line2D([], [], marker="o", linestyle="", markersize=11, color=LABEL_COLORS[k],
                           label=f"label {'AB'[k]}") for k in range(2)]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", markersize=6, color="#d1d5db",
                              label="where the word vector started"))
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=12, frameon=False)
    plt.suptitle("Schematic with invented positions, not a measurement: where do the encoder's word vectors end up?",
                 fontsize=15, fontweight="bold")
    plt.tight_layout(rect=(0, 0.07, 1, 0.95))
    plt.show()
