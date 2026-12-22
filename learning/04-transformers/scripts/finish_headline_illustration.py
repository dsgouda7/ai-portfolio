"""Correct the MAI illustration's numeric tables, feature counts, and feedback arrows.

Run after MAI generation: python scripts/finish_headline_illustration.py
Only fixed panels of the 1536-by-1024 lesson image are redrawn. Values come from
the recorded notebook run in the adjacent prompt manifest, not an image model.
"""

import json
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageColor, ImageDraw, ImageFont


LESSON = Path(__file__).resolve().parents[1]


def main():
    manifest = LESSON / "images" / "03-headline-classification-prompts.json"
    entry, = json.loads(manifest.read_text(encoding="utf-8"))
    values = entry["measured_example"]
    path = manifest.parent / entry["filename"]
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size != (1536, 1024):
        raise ValueError("This overlay expects the lesson's 1536-by-1024 MAI image.")
    draw = ImageDraw.Draw(image)
    navy, teal, amber, red = "#10243f", "#176d78", "#d08a1a", "#d34b3c"
    regular = font_manager.findfont("DejaVu Sans")
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))

    def text(x, y, value, size=18, color=navy, strong=False, anchor="la"):
        draw.text((x, y), value, fill=color, anchor=anchor,
                  font=ImageFont.truetype(bold if strong else regular, size))

    def arrow(points, color=red, width=5):
        draw.line(points, fill=color, width=width, joint="curve")
        x, y = points[-1]
        previous_x, previous_y = points[-2]
        if y < previous_y:
            triangle = [(x, y), (x - 8, y + 13), (x + 8, y + 13)]
        elif y > previous_y:
            triangle = [(x, y), (x - 8, y - 13), (x + 8, y - 13)]
        elif x < previous_x:
            triangle = [(x, y), (x + 13, y - 8), (x + 13, y + 8)]
        else:
            triangle = [(x, y), (x - 13, y - 8), (x - 13, y + 8)]
        draw.polygon(triangle, fill=color)

    def feature_row(left, top, width, height):
        for column in range(16):
            ratio = column / 15
            start, end = ImageColor.getrgb("#267f9f"), ImageColor.getrgb("#b7e5ed")
            color = tuple(round(a + ratio * (b - a)) for a, b in zip(start, end))
            draw.rectangle((left + column * width / 16, top,
                            left + (column + 1) * width / 16, top + height), fill=color)
            draw.line((left + column * width / 16, top, left + column * width / 16, top + height),
                      fill="#e1f3f5", width=1)
        draw.rounded_rectangle((left, top, left + width, top + height), radius=3, outline=teal, width=1)

    # Keep the generated artwork, but make all feature counts and numeric labels exact.
    draw.rectangle((95, 358, 251, 624), fill=image.getpixel((254, 360)))
    for row in range(6):
        feature_row(98, 363 + row * 45.6, 150, 30)
    draw.rectangle((312, 313, 536, 645), fill="#eaf4f4")
    text(424, 317, "Average six word rows", 16, teal, anchor="ma")
    for row in range(6):
        feature_row(320, 360 + row * 35, 208, 22)
    for column_x in (346, 424, 502):
        arrow([(column_x, 563), (column_x, 599)], color=teal, width=3)
    feature_row(320, 606, 208, 30)

    draw.rectangle((817, 342, 1000, 688), fill="#f3eef8")
    draw.rounded_rectangle((822, 379, 997, 604), radius=6, fill="#fbfafd")
    for row, (category, score) in enumerate(zip(values["labels"], values["raw_scores"], strict=True)):
        text(831, 395 + row * 52, category, 16, navy, strong=True)
        text(986, 395 + row * 52, f"{score:.3f}", 16, navy, anchor="ra")
    draw.rectangle((899, 689, 914, 695), fill="#fbf8ef")
    draw.line((825, 688, 993, 688), fill="#68558b", width=1)

    draw.rectangle((1059, 342, 1263, 678), fill="#faf7ed")
    largest = max(values["probabilities"])
    for row, (category, probability) in enumerate(zip(values["labels"], values["probabilities"], strict=True)):
        top = 352 + row * 78
        fill = "#e7f2e5" if category == values["gold_label"] else "#faf9f5"
        color = "#28733e" if category == values["gold_label"] else "#7853b3"
        draw.rounded_rectangle((1065, top, 1255, top + 70), radius=6, fill=fill)
        text(1073, top + 5, category, 17, color, strong=True)
        text(1248, top + 6, f"{probability:.2%}", 16, color, anchor="ra")
        draw.rounded_rectangle((1074, top + 34, 1074 + 166 * probability / largest, top + 49),
                               radius=4, fill=color)
        if probability == largest:
            text(1073, top + 50, "untrained top guess", 12, color)

    draw.rectangle((0, 695, 1535, 901), fill="#fbf8ef")
    arrow([(1408, 691), (1408, 870), (14, 870), (14, 699), (140, 699), (140, 691)])
    arrow([(678, 870), (678, 693)])
    arrow([(570, 870), (570, 700), (424, 700), (424, 691)])
    draw.rounded_rectangle((32, 714, 546, 845), radius=8, fill="#eaf4f4", outline=teal, width=2)
    text(289, 721, "One feature across the six word rows", 18, teal, strong=True, anchor="ma")
    feature_values = "   ".join(f"{value:.3f}" for value in values["first_feature_values"])
    text(289, 757, feature_values, 15, teal, anchor="ma")
    arrow([(289, 788), (289, 809)], color=teal, width=3)
    text(289, 812, f"column average = {values['first_feature_mean']:.3f}", 19, teal,
         strong=True, anchor="ma")
    text(728, 723, "Backward: feedback through the", 22, red, strong=True)
    text(728, 756, "classifier, average, and encoder", 22, red, strong=True)
    text(728, 800, "No weights change until an optimizer step.", 18, navy)

    # The loss panel's two numbers come from the same recorded run as every other number
    probability_fill, loss_fill = image.getpixel((1404, 455)), image.getpixel((1330, 560))
    draw.rectangle((1360, 476, 1450, 502), fill=probability_fill)
    gold = values["labels"].index(values["gold_label"])
    text(1404, 478, f"{values['probabilities'][gold]:.2%}", 17, "#1f4d2c", strong=True, anchor="ma")
    draw.rectangle((1352, 558, 1458, 596), fill=loss_fill)
    text(1404, 560, f"{values['first_loss']:.3f}", 32, "#b06b1f", strong=True, anchor="ma")
    # The generated note garbled two words, so redraw it
    note_fill = image.getpixel((1440, 940))
    draw.rectangle((262, 921, 1420, 960), fill=note_fill)
    text(268, 930, "cross_entropy(raw_scores, labels) handles the softmax-based loss internally. "
         "Do not pass probabilities into it.", 17, navy)
    image.save(path)
    print("Finished exact numeric and feedback overlays:", path.name)


if __name__ == "__main__":
    main()
