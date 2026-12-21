"""Redraw the parts of the MAI architectures candidate that must be exact.

Run after MAI generation: python scripts/finish_architectures_illustration.py
MAI draws the three-panel layout well but garbles small structure: it leaves an empty box in the encoder stack,
drops a target token, draws two-way cross-attention arrows, never shows the encoder's and decoder's own
self-attention, and breaks the causal arrow pattern. This script paints those regions over with the right content.
It expects the 1248-by-1664 image from the adjacent prompt manifest, and does not call an image model.
"""

from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont


LESSON = Path(__file__).resolve().parents[1]
IMAGE = LESSON / "images" / "02-three-transformer-architectures-mai.png"
BACKGROUND, BLUE, AMBER, ARROW, WHITE = (8, 22, 40), (51, 110, 200), (203, 130, 38), (233, 170, 60), (245, 245, 245)
BLUE_ARROW, BLUE_TEXT, AMBER_TEXT = (110, 165, 245), (125, 175, 255), (240, 175, 70)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Prefer a sans font close to the generated text; fall back to the DejaVu Sans that ships with matplotlib."""
    properties = font_manager.FontProperties(family=["Segoe UI", "Arial", "DejaVu Sans"], weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(properties), size)


def main(path: Path = IMAGE) -> Path:
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size != (1248, 1664):
        raise ValueError("This overlay expects the 1248-by-1664 MAI image.")
    draw = ImageDraw.Draw(image)

    def tile(left, top, width, height, label, color, size=15):
        draw.rounded_rectangle((left, top, left + width, top + height), radius=7, fill=color)
        draw.text((left + width / 2, top + height / 2), label, fill=WHITE, font=load_font(size, True), anchor="mm")

    def text(x, y, value, color=WHITE, size=14, bold=False):
        draw.text((x, y), value, fill=color, font=load_font(size, bold), anchor="ma")

    def arrow(start, end, color=ARROW, head=9, width=2):
        draw.line([start, end], fill=color, width=width)
        (x0, y0), (x1, y1) = start, end
        length = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5, 1)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        base = (x1 - ux * head, y1 - uy * head)
        draw.polygon([end, (base[0] - uy * head / 2, base[1] + ux * head / 2),
                      (base[0] + uy * head / 2, base[1] - ux * head / 2)], fill=color)

    def looks_back(centers, top, bottom, words, color, arrow_color, allowed, width=76, height=28, size=15, spread=14):
        """Two rows of the same words; an arrow runs from an asking word (top) to a word it may look at (bottom)."""
        for center, word in zip(centers, words):
            tile(center - width / 2, top, width, height, word, color, size)
            tile(center - width / 2, bottom, width, height, word, color, size)
        incoming = {j: [i for i in range(len(words)) if allowed(i, j)] for j in range(len(words))}
        outgoing = {i: [j for j in range(len(words)) if allowed(i, j)] for i in range(len(words))}
        for asking, looked_at_words in outgoing.items():
            for looked_at in looked_at_words:
                start_x = centers[asking] + (looked_at_words.index(looked_at) - (len(looked_at_words) - 1) / 2) * spread
                askers = incoming[looked_at]
                end_x = centers[looked_at] + (askers.index(asking) - (len(askers) - 1) / 2) * spread
                arrow((start_x, top + height + 2), (end_x, bottom - 2), arrow_color, head=9)

    # The encoder stack has exactly two boxes
    draw.rectangle((240, 899, 410, 964), fill=BACKGROUND)

    # Target so far: <start>, on, the
    draw.rectangle((456, 970, 652, 1024), fill=BACKGROUND)
    for left, width, label in [(470, 72, "<start>"), (548, 38, "on"), (592, 44, "the")]:
        tile(left, 978, width, 38, label, AMBER, 16)

    # Encoder side: the encoder's own attention, every source word looking at every source word
    draw.rectangle((54, 918, 226, 1112), fill=BACKGROUND)
    text(140, 924, "Encoder: both ways", BLUE_TEXT, 15, True)
    looks_back([82, 142, 202], 952, 1040, ["the", "cat", "sat"], BLUE, BLUE_ARROW, lambda asking, other: True,
               width=54, height=28, size=14, spread=10)

    # Decoder side: its own masked attention, then cross-attention onto the encoder's notes
    draw.rectangle((668, 680, 1006, 1112), fill=BACKGROUND)
    middle = 836
    text(middle, 690, "Decoder: itself and earlier words only", AMBER_TEXT, 15, True)
    looks_back([middle - 92, middle, middle + 92], 716, 806, ["<start>", "on", "the"], AMBER, ARROW,
               lambda asking, other: other <= asking)

    text(middle, 866, "Cross-attention: target looks at source", WHITE, 15, True)
    text(740, 892, "encoder notes", BLUE_TEXT, 14)
    text(932, 892, "decoder", AMBER_TEXT, 14)
    rows = [914, 958, 1002]
    for row, word in zip(rows, ["the", "cat", "sat"]):
        tile(700, row, 76, 28, word, BLUE)
    for row, word in zip(rows, ["<start>", "on", "the"]):
        tile(894, row, 76, 28, word, AMBER)
    for target_index, target_row in enumerate(rows):
        for source_index, source_row in enumerate(rows):
            arrow((892, target_row + 14 + (source_index - 1) * 8), (779, source_row + 14 + (target_index - 1) * 8),
                  ARROW, head=9, width=2)
    text(middle, 1046, "each target word looks at every source word", WHITE, 14)

    # Decoder-only: each word looks at itself and earlier words only
    draw.rectangle((576, 1258, 860, 1476), fill=BACKGROUND)
    words = ["the", "cat", "sat", "on", "the"]
    centers_x = [583 + 55 * index + 22 for index in range(5)]
    for center, word in zip(centers_x, words):
        draw.rounded_rectangle((center - 22, 1268, center + 22, 1304), radius=7, fill=AMBER)
        draw.text((center, 1286), word, fill=WHITE, font=load_font(15, True), anchor="mm")
        draw.rounded_rectangle((center - 22, 1430, center + 22, 1466), radius=7, fill=AMBER)
        draw.text((center, 1448), word, fill=WHITE, font=load_font(15, True), anchor="mm")
    for asking, asking_x in enumerate(centers_x):
        for looked_at in range(asking + 1):
            arrow((asking_x - 16 + 8 * looked_at, 1306), (centers_x[looked_at] - 16 + 8 * (asking - looked_at), 1428))

    image.save(path)
    print("Finished exact architecture overlays:", path.name)
    return path


if __name__ == "__main__":
    main()
