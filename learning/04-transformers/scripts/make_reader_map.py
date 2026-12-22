"""Draw the Stage 04 route map shown in the README (six Parts, teaching order).

Run from anywhere:
    python scripts/make_reader_map.py [--out IMAGE_DIR]

The picture is drawn in code so every Part number and label matches the notebooks.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

LESSON = Path(__file__).resolve().parents[1]
FIGURE_FILENAME = "04-reader-map.png"
ORANGE, GREEN = "#e8710a", "#2e9e3f"

# part number, what the Part is about, tag, main colour, stripe colour, caption under the card
CARDS = [
    (1, "tokens look at\ntokens, then learn\nwhere they stand", "new", ORANGE, None, "the cat sat on the mat"),
    (2, "the shared parts and\nthe three wirings", "new", ORANGE, None, "the cat sat on the mat"),
    (3, "reader: fill blanks,\nthen specialize\n(encoder-only)", "new + reuse", ORANGE, GREEN, "headlines, then place\nparagraphs"),
    (4, "writer: one growing\npage (decoder-only)", "new + reuse", ORANGE, GREEN, "write the next word"),
    (5, "reader + writer\n(encoder-decoder)", "reuse + new", GREEN, ORANGE, "Wikipedia writer,\nthen reverse words"),
    (6, "modern block for\nthe writer", "refine + reuse", GREEN, None, "KV cache"),
]


def draw(out):
    figure, axis = plt.subplots(figsize=(16, 6.4))
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 6.4)
    axis.axis("off")
    axis.text(8, 5.75, "Stage 04 route (teaching order, not history)", ha="center", va="center", fontsize=22, fontweight="bold")
    axis.plot([3.2, 12.8], [5.4, 5.4], color="#333333", linewidth=2)

    width, height, gap, left, bottom = 2.25, 2.7, 0.4, 0.45, 2.0
    for index, (part, about, tag, main, stripe, caption) in enumerate(CARDS):
        x = left + index * (width + gap)
        axis.add_patch(FancyBboxPatch((x, bottom), width, height, boxstyle="round,pad=0.02,rounding_size=0.18",
                                      facecolor="white", edgecolor=main, linewidth=3))
        if stripe:
            axis.add_patch(Rectangle((x + 0.12, bottom + height - 0.11), width - 0.24, 0.09, facecolor=stripe, edgecolor="none"))
        axis.text(x + width / 2, bottom + height - 0.55, f"Part {part}", ha="center", va="center", fontsize=20,
                  fontweight="bold", color=main)
        axis.plot([x + 0.2, x + width - 0.2], [bottom + height - 0.95, bottom + height - 0.95], color="#555555", linewidth=1.2)
        axis.text(x + width / 2, bottom + 1.0, about, ha="center", va="center", fontsize=11.8, linespacing=1.3)
        axis.add_patch(FancyBboxPatch((x + 0.3, bottom + 0.12), width - 0.6, 0.38, boxstyle="round,pad=0.02,rounding_size=0.15",
                                      facecolor="white", edgecolor=stripe or main, linewidth=2))
        axis.text(x + width / 2, bottom + 0.31, tag, ha="center", va="center", fontsize=11.5, color=stripe or main)
        axis.text(x + width / 2, bottom - 0.45, caption, ha="center", va="center", fontsize=11, color="#333333", linespacing=1.25)
        if index < len(CARDS) - 1:
            axis.add_patch(FancyArrowPatch((x + width + 0.03, bottom + height / 2), (x + width + gap - 0.03, bottom + height / 2),
                                           arrowstyle="-|>", mutation_scale=18, color="#444444", linewidth=2))

    for offset, (colour, label) in enumerate([(ORANGE, "new mechanism"), (GREEN, "deliberate reuse")]):
        y = 0.75 - offset * 0.42
        axis.add_patch(Rectangle((11.2, y - 0.14), 0.9, 0.28, facecolor=colour, edgecolor="none"))
        axis.text(12.3, y, label, va="center", fontsize=13)
    path = out / FIGURE_FILENAME
    figure.savefig(path, dpi=100, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    return path


def main(out: Path = LESSON / "images") -> Path:
    out.mkdir(parents=True, exist_ok=True)
    return draw(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=LESSON / "images")
    print(main(parser.parse_args().out))
