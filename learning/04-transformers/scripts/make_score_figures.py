"""Draw Part 1's score figures and Part 2's exact attention-shape diagram.

Run from anywhere: python scripts/make_score_figures.py [--out IMAGE_DIR]
Use --attention-shapes to draw only Part 2's diagram.
Every number on a figure is computed here from the same hand-set values the
notebook uses, and each figure is checked for overlapping or spilling text.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import torch


LESSON = Path(__file__).resolve().parents[1]
BACKGROUND, PANEL, TEXT, MUTED = "#1a1a2e", "#253047", "#e2e8f0", "#94a3b8"
BLUE, AMBER = "#38bdf8", "#fbbf24"
TOKENS = ["the", "cat", "sat", "on", "the", "mat"]
QUESTION = [0.8, 0.4, 0.9, 0.1, 0.2, 0.3, 0.1, 0.7]  # sat's question
KEY = [0.9, 0.5, 0.8, 0.2, 0.1, 0.1, 0.0, 0.8]  # cat's key
SAT_RAW_SCORES = [0.99, 2.27, 1.16, 0.85, 0.83, 1.56]
VALUE = [10, 8, 9, 7, 1, 2, 1, 1]  # cat's value vector
FONT_SCALE = 1.2  # keeps the labels readable at notebook width


class Canvas:
    """A 100-unit-wide drawing area with square units and checked text."""

    def __init__(self, height: float, title: str):
        self.height = height
        self.figure = plt.figure(figsize=(11, height * 0.11), facecolor=BACKGROUND)
        self.axes = self.figure.add_axes([0, 0, 1, 1])
        self.axes.set(xlim=(0, 100), ylim=(height, 0))
        self.axes.axis("off")
        self.texts, self.hosts = [], []
        self.text(3, 4, title, 15, TEXT, weight="bold")

    def text(self, x, y, value, size=11, color=TEXT, ha="left", weight="normal", rotation=0):
        artist = self.axes.text(x, y, value, fontsize=size * FONT_SCALE, color=color, ha=ha,
                                va="center", fontweight=weight, rotation=rotation)
        self.texts.append(artist)
        return artist

    def cell(self, x, y, w, h, value, color, size=10, fill=PANEL):
        rect = Rectangle((x, y), w, h, facecolor=fill, edgecolor=color, linewidth=1.2)
        self.axes.add_patch(rect)
        artist = self.text(x + w / 2, y + h / 2, value, size, color, ha="center")
        self.hosts.append((artist, rect))

    def box(self, x, y, w, h, color="#475569"):
        self.axes.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                           facecolor=PANEL, edgecolor=color, linewidth=1.2))

    def arrow(self, start, end, color=MUTED):
        self.axes.annotate("", xy=end, xytext=start,
                           arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 1.6})

    def save(self, path: Path):
        self.figure.canvas.draw()
        renderer = self.figure.canvas.get_renderer()
        frame = self.figure.bbox
        boxes = [(artist, artist.get_window_extent(renderer)) for artist in self.texts]
        problems = []
        for index, (artist, bounds) in enumerate(boxes):
            if (bounds.x0 < frame.x0 + 4 or bounds.x1 > frame.x1 - 4
                    or bounds.y0 < frame.y0 + 4 or bounds.y1 > frame.y1 - 4):
                problems.append(f"outside the canvas: {artist.get_text()!r}")
            for other, other_bounds in boxes[index + 1:]:
                if bounds.overlaps(other_bounds):
                    problems.append(f"overlap: {artist.get_text()!r} / {other.get_text()!r}")
        for artist, rect in self.hosts:
            inside, host = artist.get_window_extent(renderer), rect.get_window_extent(renderer)
            if inside.x0 < host.x0 or inside.x1 > host.x1 or inside.y0 < host.y0 or inside.y1 > host.y1:
                problems.append(f"spills out of its cell: {artist.get_text()!r}")
        if problems:
            raise AssertionError(f"{path.name}: " + "; ".join(problems))
        self.figure.savefig(path, dpi=170, facecolor=BACKGROUND)
        plt.close(self.figure)


def eight_comparisons(out: Path) -> Path:
    question = torch.tensor(QUESTION, dtype=torch.float64)
    key = torch.tensor(KEY, dtype=torch.float64)
    products = question * key
    total = products.sum().item()
    assert abs(total - 2.27) < 1e-12 and abs(total - SAT_RAW_SCORES[1]) < 1e-12
    canvas = Canvas(46, "Eight little comparisons become one score")
    rows = [("sat's question", question, BLUE, 12, "{:.1f}"),
            ("cat's key", key, AMBER, 21, "{:.1f}"),
            ("multiplied", products, TEXT, 32, "{:.2f}")]
    for label, values, color, top, template in rows:
        canvas.text(3, top + 2.75, label, 11, color)
        for index, number in enumerate(values.tolist()):
            canvas.cell(26 + index * 6.2, top, 6.2, 5.5, template.format(number), color)
    canvas.text(50.6, 29.25, "multiply each matching pair", 9.5, MUTED, ha="center")
    canvas.arrow((76.2, 34.75), (78.8, 34.75))
    canvas.box(79, 12, 19, 25.5)
    canvas.text(88.5, 16.5, "add them up", 10, MUTED, ha="center")
    canvas.text(88.5, 22.5, f"{total:.2f}", 22, AMBER, ha="center", weight="bold")
    canvas.text(88.5, 28.5, "÷ √8", 11, TEXT, ha="center")
    canvas.text(88.5, 33.5, f"{total / math.sqrt(8):.3f}", 17, AMBER, ha="center", weight="bold")
    canvas.text(3, 43, "One plain number (a scalar) for the pair sat → cat. That is its score.",
                11.5, MUTED)
    path = out / "01-eight-comparisons-one-score.png"
    canvas.save(path)
    return path


def where_the_eight_goes(out: Path) -> Path:
    unit, middle = 2.4, 22
    canvas = Canvas(42, "The 8 is added away; the six words stay")
    shapes = [("Q", 9, 6, 8, "Questions", "6 words × 8"),
              ("K", 38, 8, 6, "Keys, flipped", "8 × 6 words"),
              ("S", 60, 6, 6, "Scores", "6 × 6")]
    for name, left, rows, columns, name_text, size_text in shapes:
        width, height = columns * unit, rows * unit
        top = middle - height / 2
        canvas.axes.add_patch(Rectangle((left, top), width, height, facecolor=PANEL,
                                        edgecolor="#475569", linewidth=1.4))
        canvas.text(left + width / 2, middle - 1.1, name_text, 10.5, TEXT, ha="center")
        canvas.text(left + width / 2, middle + 1.6, size_text, 10.5, MUTED, ha="center")
        side = {"Q": "6 words", "K": "8 numbers", "S": "6 words"}[name]
        side_color = AMBER if name == "K" else BLUE
        canvas.text(left - 2.2, middle, side, 9.5, side_color, ha="center", rotation=90)
        bottom = {"Q": ("8 numbers", AMBER), "K": ("6 words", BLUE), "S": ("6 words", BLUE)}[name]
        canvas.text(left + width / 2, top + height + 3, bottom[0], 9.5, bottom[1], ha="center")
    canvas.text(33.2, middle, "×", 18, TEXT, ha="center")
    canvas.text(55.6, middle, "=", 18, TEXT, ha="center")
    canvas.box(79, 10, 19.5, 23)
    for index, line in enumerate(["The two 8s face each", "other, so they are", "multiplied and added",
                                  "away. What is left:", "6 × 6 scores, one per", "pair of words."]):
        canvas.text(80.5, 14.5 + index * 3.1, line, 10, AMBER if index == 4 else TEXT)
    canvas.text(3, 39, "Only the feature width (8) disappears. "
                "The six-word context sits on both sides of the score grid.", 11, MUTED)
    path = out / "01-where-the-eight-goes.png"
    canvas.save(path)
    return path


def one_weight_one_knob(out: Path) -> Path:
    raw = torch.tensor(SAT_RAW_SCORES, dtype=torch.float64)
    scores = raw / math.sqrt(8)
    weights = torch.softmax(scores, dim=0)
    cat = TOKENS.index("cat")
    assert abs(weights.sum().item() - 1) < 1e-12 and abs(weights[cat].item() - 0.2327892) < 1e-6
    value = torch.tensor(VALUE, dtype=torch.float64)
    scaled = weights[cat] * value
    canvas = Canvas(53, "One score becomes one weight, and one weight turns one knob")
    canvas.text(3, 10, "sat's six scaled scores", 11, TEXT, weight="bold")
    canvas.text(45, 10, "six weights (add to 1)", 11, TEXT, weight="bold")
    canvas.text(75, 10, "cat's weight is the knob", 11, TEXT, weight="bold")
    for index, token in enumerate(TOKENS):
        top, color = 14 + index * 4.6, AMBER if index == cat else BLUE
        for left, number, label_left, scale, template in [
                (9, scores[index].item(), 3, 17 / 0.9, "{:.3f}"),
                (51, weights[index].item(), 45, 14 / 0.25, "{:.3f}")]:
            canvas.text(label_left, top + 1.7, token, 10.5, TEXT if index != cat else AMBER)
            canvas.axes.add_patch(Rectangle((left, top), number * scale, 3.4, facecolor=color,
                                            edgecolor="none"))
            canvas.text(left + number * scale + 1, top + 1.7, template.format(number), 9.5, color)
    canvas.text(51, 43.5, f"sum = {weights.sum().item():.3f}", 10, MUTED)
    canvas.text(37.5, 24.2, "softmax", 10, MUTED, ha="center")
    canvas.arrow((32, 26.5), (43, 26.5))
    weight = weights[cat].item()
    canvas.axes.add_patch(Rectangle((75.5, 17.6), 21, 0.8, facecolor="#475569", edgecolor="none"))
    canvas.axes.add_patch(Circle((75.5 + weight * 21, 18), 1.6, facecolor=AMBER, edgecolor="none"))
    canvas.text(75.5 + weight * 21, 21.8, f"{weight:.3f}", 11, AMBER, ha="center", weight="bold")
    canvas.text(75, 25, "cat's value vector", 9, AMBER)
    for index, (original, result) in enumerate(zip(value.tolist(), scaled.tolist())):
        canvas.cell(75 + index * 2.7, 27, 2.7, 4, f"{original:g}", AMBER, 7.5)
        canvas.cell(75 + index * 2.7, 41.5, 2.7, 4, f"{result:.2f}", AMBER, 6.5)
    canvas.text(75, 36, f"↓ × {weight:.3f} on every entry", 9.5, TEXT)
    canvas.text(75, 39.5, "scaled vector", 9, AMBER)
    canvas.text(3, 50, "One weight multiplies every number in the vector: like one knob that "
                "raises the vocals and the bass together.", 11, MUTED)
    path = out / "01-one-score-one-weight-one-knob.png"
    canvas.save(path)
    return path


def attention_shapes(out: Path) -> Path:
    canvas = Canvas(86, "Two sentences: split Q/K/V, attend, glue")
    canvas.text(3, 10, "Q is shown; K and V follow the same rearrangement. Projections read the full incoming row.",
                9.5, MUTED)
    palettes = [
        [BLUE, AMBER, "#4ade80", "#c084fc"],
        ["#fb7185", "#2dd4bf", "#fb923c", "#f472b6"],
    ]
    sentences = [TOKENS, ["the", "mat", "sat", "on", "the", "cat"]]

    def grid(left, top, rows, columns, width, height, column_colors, name):
        outline = column_colors[0] if len(set(column_colors)) == 1 else MUTED
        for thickness, alpha in [(5, 0.15), (1.2, 1.0)]:
            canvas.axes.add_patch(FancyBboxPatch(
                (left - 0.2, top - 0.2), width + 0.4, height + 0.4,
                boxstyle="round,pad=0,rounding_size=0.3",
                facecolor=BACKGROUND if alpha == 1.0 else "none",
                edgecolor=outline, linewidth=thickness, alpha=alpha,
            ))
        background = matplotlib.colors.to_rgb(BACKGROUND)
        for row in range(rows):
            for column in range(columns):
                color = column_colors[column]
                fill = tuple(0.4 * value + 0.6 * base
                             for value, base in zip(matplotlib.colors.to_rgb(color), background))
                canvas.axes.add_patch(Rectangle(
                    (left + column * width / columns, top + row * height / rows),
                    width / columns, height / rows,
                    facecolor=fill, edgecolor=color, linewidth=0.6,
                    gid=f"{name}:{row}:{column}",
                ))

    stages = [
        (11.6, "Q after W_Q", "one row per word", "(2, 6, 16)"),
        (31, "Regroup", "view + transpose", "(2, 4, 6, 4)"),
        (51, "Score", "Q @ K.T, scale, softmax", "(2, 4, 6, 6)"),
        (71, "Blend", "weights @ V", "(2, 4, 6, 4)"),
        (91.6, "Glue (before W_O)", "transpose + view", "(2, 6, 16)"),
    ]
    for center, title, operation, shape in stages:
        canvas.text(center, 16, title, 9.5, TEXT, ha="center", weight="bold")
        canvas.text(center, 19.5, operation, 7.5, MUTED, ha="center")
        canvas.text(center, 70.5, shape, 10, TEXT, ha="center")
    for batch, (tokens, colors) in enumerate(zip(sentences, palettes)):
        top = 29 + batch * 26
        letter = chr(65 + batch)
        canvas.text(3, top - 7, f"Sentence {letter} (item {batch})", 9, TEXT, weight="bold")
        for start, end in [(19.2, 22.8), (39.2, 42.8), (59.2, 62.8), (79.2, 80.8)]:
            canvas.arrow((start, top + 4.8), (end, top + 4.8))
        for stage, left in [("input", 4.4), ("output", 84.4)]:
            grid(left, top, 6, 16, 14.4, 9.6, [color for color in colors for _ in range(4)],
                 f"{stage}-{batch}")
            for row, token in enumerate(tokens):
                canvas.text(left - 0.7, top + row * 1.6 + 0.8, token, 8, TEXT, ha="right")
            for head, color in enumerate(colors):
                canvas.text(left + (head * 4 + 2) * 0.9, top - 4, f"{letter}{head}",
                            8, color, ha="center", weight="bold")
        for stage, center, columns in [("regroup", 31, 4), ("score", 51, 6), ("blend", 71, 4)]:
            for head, color in enumerate(colors):
                canvas.text(center + (head - 1.5) * 3.3, top - 6, f"{letter}{head}",
                            8, color, ha="center", weight="bold")
            # Draw back-to-front to retain the original stacked-card representation.
            for head in range(3, -1, -1):
                left = center - 4.9 + head * 1.1
                grid(left, top - head * 1.1, 6, columns, 6.5, 9.6, [colors[head]] * columns,
                     f"{stage}-{batch}-{head}")

    canvas.text(3, 75, "Each input and glued row has 16 slots. Each head card is 6 x 4; each score card is 6 x 6.",
                9.5, MUTED)
    canvas.text(3, 79, "Eight colored slices = 2 sentences x 4 shared heads. A0 and B0 share head weights, not token rows.",
                9, MUTED)
    canvas.text(3, 83, "Glue keeps all four slices for each word. W_O mixes them afterward; the head colors end at this join.",
                9, MUTED)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "02-attention-shapes-mai.png"
    canvas.save(path)
    return path


def main(out: Path = LESSON / "images") -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [eight_comparisons(out), where_the_eight_goes(out), one_weight_one_knob(out)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=LESSON / "images")
    parser.add_argument("--attention-shapes", action="store_true")
    arguments = parser.parse_args()
    written_paths = [attention_shapes(arguments.out)] if arguments.attention_shapes else main(arguments.out)
    for written in written_paths:
        print("Saved", written)
