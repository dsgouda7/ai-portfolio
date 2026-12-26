"""Pictures for the position material of Part 1 (Sections 2 and 3), plus a play-button wrapper for animations.

The notebook computes the numbers; every helper here only draws what it is given.
"""

import html
import json
import math
import re
import uuid
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from lib import attention_visuals

SINE_COLOR = "#d97706"
COSINE_COLOR = "#2563eb"
HAND_COLORS = ["#dc2626", "#d97706", "#15803d", "#2563eb", "#7c3aed", "#0891b2", "#be185d", "#4b5563"]
WORD_COLOR = "#cbd5e1"
POSITION_COLOR = "#fde68a"


def _array(values) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=float)


def _ink(value: float, limit: float) -> str:
    return "white" if abs(value) > 0.6 * limit else "#111827"


def plot_wheel_to_waves(pair_values, speed: float, highlight: int = 2) -> None:
    """A point on a wheel: its height is the sine wave and its sideways place is the cosine wave."""
    values = _array(pair_values)  # column 0 = sine (height), column 1 = cosine (sideways)
    count = len(values)
    colors = plt.cm.plasma(np.linspace(0.05, 0.85, count))
    fig = plt.figure(figsize=(13.5, 5.6))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.45], hspace=0.38, wspace=0.16)
    wheel = fig.add_subplot(grid[:, 0])
    sine_axis = fig.add_subplot(grid[0, 1])
    cosine_axis = fig.add_subplot(grid[1, 1], sharex=sine_axis)

    wheel.add_patch(Circle((0, 0), 1, fill=False, color="#9ca3af", lw=2))
    wheel.axhline(0, color="#d1d5db", lw=1)
    wheel.axvline(0, color="#d1d5db", lw=1)
    for position, (height, sideways) in enumerate(values):
        wheel.scatter(sideways, height, s=130, color=colors[position], zorder=3, edgecolor="white")
        wheel.text(1.2 * sideways, 1.2 * height, str(position), ha="center", va="center",
                   fontsize=12, color=colors[position], fontweight="bold")
    height, sideways = values[highlight]
    wheel.plot([0, sideways], [0, height], color="#111827", lw=2.5, zorder=2)
    wheel.plot([0, sideways], [0, 0], color=COSINE_COLOR, lw=6, solid_capstyle="butt", zorder=2)
    wheel.plot([sideways, sideways], [0, height], color=SINE_COLOR, lw=6, solid_capstyle="butt", zorder=2)
    wheel.text(-1.4, -1.38, f"blue bar: sideways = cosine = {sideways:+.2f}", color=COSINE_COLOR, fontsize=12, va="center")
    wheel.text(-1.4, -1.6, f"orange bar: height = sine = {height:+.2f}", color=SINE_COLOR, fontsize=12, va="center")
    wheel.set(xlim=(-1.45, 1.45), ylim=(-1.75, 1.45), aspect="equal", xticks=[], yticks=[])
    wheel.set_title(f"A point goes round a wheel, {speed:g} radian per position\n"
                    f"(dot labels are positions; position {highlight} is highlighted)", fontsize=12)

    smooth = np.linspace(0, count - 1, 400)
    for axis, column, curve, color, name in [
        (sine_axis, 0, np.sin(smooth * speed), SINE_COLOR, "sine = the point's height  (d0)"),
        (cosine_axis, 1, np.cos(smooth * speed), COSINE_COLOR, "cosine = the point's sideways place  (d1)"),
    ]:
        axis.plot(smooth, curve, color=color, lw=2.2, alpha=0.8)
        axis.scatter(range(count), values[:, column], s=90, color=colors, zorder=3, edgecolor="white")
        axis.axvline(highlight, color="#6b7280", ls=":", lw=1.5)
        axis.scatter([highlight], [values[highlight, column]], s=260, facecolor="none",
                     edgecolor="#111827", lw=2.5, zorder=4)
        for edge in (-1, 1):
            axis.axhline(edge, color="#9ca3af", ls="--", lw=1)
        axis.set(ylim=(-1.4, 1.4), ylabel=name.split("  ")[0].split(" = ")[0])
        axis.set_title(name, fontsize=12, loc="left")
    cosine_axis.set_xlabel("position in the sentence", fontsize=12)
    sine_axis.tick_params(labelbottom=False)
    cosine_axis.set_xticks(range(count))
    fig.suptitle("Sine and cosine are one point going round a wheel; position just reads the point off two ways",
                 fontsize=14, y=1.06)
    plt.show()


def plot_clock_hands(positions: Sequence[int], pattern, speeds: Sequence[float], title: str) -> None:
    """Rows of dials (one per hand) turned to each position, with the signature numbers they spell below."""
    values = _array(pattern)
    count, width = values.shape
    hands = width // 2
    row_gap, cell_height = 1.3, 0.5
    heat_top = -row_gap * (hands - 1) - 1.9
    fig, axis = plt.subplots(figsize=(0.95 * (count + 4.2), 0.95 * (-heat_top + cell_height * width + 1.3)))
    for column, position in enumerate(positions):
        axis.text(column, 0.62, f"position\n{position}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    for hand in range(hands):
        y = -row_gap * hand
        color = HAND_COLORS[hand % len(HAND_COLORS)]
        speed = speeds[hand]
        axis.text(-0.7, y, f"hand {hand}: speed {speed:.3g}\nturns once every\n{2 * math.pi / speed:,.0f} positions",
                  ha="right", va="center", fontsize=10, color=color, fontweight="bold")
        for column, position in enumerate(positions):
            sine, cosine = values[column, 2 * hand], values[column, 2 * hand + 1]
            axis.add_patch(Circle((column, y), 0.42, fill=False, color="#9ca3af", lw=1.5))
            axis.annotate("", xy=(column + 0.42 * cosine, y + 0.42 * sine), xytext=(column, y),
                          arrowprops=dict(arrowstyle="-|>", color=color, lw=2.8))
            angle = position * speed
            axis.text(column, y - 0.56, f"{angle:.2f} rad" if angle < 10 else f"{angle:.0f} rad",
                      ha="center", va="top", fontsize=9, color="#4b5563")
    axis.text((count - 1) / 2, heat_top + 0.3, "The signature of each position = the same numbers, read off the arrows "
              "(across = cosine, up = sine)", ha="center", va="center", fontsize=10.5, color="#111827", fontweight="bold")
    for number in range(width):
        y = heat_top - cell_height * number
        hand = number // 2
        axis.text(-0.55, y - cell_height / 2, f"d{number}  {'cosine' if number % 2 else 'sine'} of hand {hand}",
                  ha="right", va="center", fontsize=9.5, color=HAND_COLORS[hand % len(HAND_COLORS)])
        for column in range(count):
            value = values[column, number]
            axis.add_patch(Rectangle((column - 0.5, y - cell_height), 1, cell_height,
                                     facecolor=plt.cm.RdBu_r((value + 1) / 2), edgecolor="white", lw=1.5))
            axis.text(column, y - cell_height / 2, f"{value:+.2f}", ha="center", va="center",
                      fontsize=10, color=_ink(value, 1))
    axis.set(xlim=(-4.2, count - 0.4), ylim=(heat_top - cell_height * width - 0.15, 1.9), aspect="equal")
    axis.axis("off")
    axis.set_title(title, fontsize=13, pad=4)
    plt.show()


def plot_pattern_plus_words(tokens: Sequence[str], word_rows, pattern, summed) -> None:
    """Three number tables side by side: the words, plus the sine/cosine pattern, equals what attention receives."""
    tables = [_array(word_rows), _array(pattern), _array(summed)]
    count, width = tables[0].shape
    hands = width // 2
    names = []
    for number in range(width):
        hand = number // 2
        speed_word = "fast hand" if hand == 0 else "slow hand" if hand == hands - 1 else f"hand {hand}"
        names.append(f"d{number}\n{'cosine' if number % 2 else 'sine'}\n{speed_word}")
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1, 0.14, 1, 0.14, 1]})
    panels = [(axes[0], tables[0], "1. the words\n(their own numbers)", [f"{t} (word {i})" for i, t in enumerate(tokens)]),
              (axes[2], tables[1], "2. the position pattern\n(sine and cosine of each hand)", [f"position {i}" for i in range(count)]),
              (axes[4], tables[2], "3. words + pattern\n(what attention receives)", [f"{t} @ {i}" for i, t in enumerate(tokens)])]
    for axis, table, title, row_names in panels:
        axis.imshow(table, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
        for row in range(count):
            for column in range(width):
                axis.text(column, row, f"{table[row, column]:+.2f}", ha="center", va="center",
                          fontsize=10.5, color=_ink(table[row, column], 2))
        axis.set_xticks(range(width), names, fontsize=9.5)
        axis.xaxis.tick_top()
        axis.set_yticks(range(count), row_names, fontsize=10.5)
        axis.set_title(title, fontsize=12, pad=62)
        axis.tick_params(length=0)
    for axis, symbol in [(axes[1], "+"), (axes[3], "=")]:
        axis.text(0.5, 0.5, symbol, ha="center", va="center", fontsize=34, fontweight="bold")
        axis.axis("off")
    slow_first = 2 * (hands - 1)
    axes[2].add_patch(Rectangle((slow_first - 0.5, -0.5), 2, count, fill=False, edgecolor="#dc2626", lw=3))
    slow_sine = tables[1][:, slow_first]
    slow_cosine = tables[1][:, slow_first + 1]
    axes[2].text(width / 2 - 0.5, count - 0.35,
                 f"red box: the slowest hand. Over these {count} positions its sine only\n"
                 f"goes {slow_sine[0]:.2f} -> {slow_sine[-1]:.2f} and its cosine stays near {slow_cosine.mean():.2f}",
                 ha="center", va="top", fontsize=10.5, color="#dc2626")
    plt.show()


def plot_pattern_by_width(tokens: Sequence[str], tables: dict) -> None:
    """The same positions with 4, 8 and 16 numbers: more numbers means more hands that visibly differ."""
    widths = list(tables)
    fig, axes = plt.subplots(1, len(widths), figsize=(15.5, 4.4), gridspec_kw={"width_ratios": widths})
    image = None
    for axis, width in zip(axes, widths):
        table = _array(tables[width])
        image = axis.imshow(table, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        swings = [table[:, 2 * hand].max() - table[:, 2 * hand].min() for hand in range(width // 2)]
        axis.set_xticks([2 * hand + 0.5 for hand in range(width // 2)],
                        [f"h{hand}\nmoves\n{swing:.2f}" for hand, swing in enumerate(swings)], fontsize=9.5)
        axis.set_yticks(range(len(table)), [f"{t} @ {i}" for i, t in enumerate(tokens)] if axis is axes[0] else [""] * len(table), fontsize=10.5)
        for boundary in range(1, width // 2):
            axis.axvline(2 * boundary - 0.5, color="white", lw=3)
        axis.xaxis.tick_top()
        axis.set_title(f"{width} numbers = {width // 2} hands", fontsize=12, pad=58)
        axis.tick_params(length=0)
    fig.colorbar(image, ax=list(axes), shrink=0.8, label="number in the pattern")
    fig.text(0.45, 0.0, "h0 is the fastest hand. 'moves' = how far that hand's sine number travels over these six positions",
             ha="center", fontsize=11.5)
    plt.show()


def plot_where_position_goes() -> None:
    """Two flow charts: position added before the learned conversion, or turned in after it."""
    fig, axis = plt.subplots(figsize=(14.5, 6.6))
    axis.set(xlim=(0, 14.5), ylim=(0, 7.4))
    axis.axis("off")

    def box(x, y, text, color, width=2.3, height=1.0, edge="#475569", dashed=False):
        axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.05,rounding_size=0.15",
                                      facecolor=color, edgecolor=edge, lw=2.2, ls="--" if dashed else "-"))
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=11.5)

    def arrow(start, end, color="#334155"):
        axis.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=2.4))

    top, bottom = 5.0, 1.2
    axis.text(0.1, 7.1, "A. Add position first (what Section 2 did)", fontsize=14, fontweight="bold", color="#b91c1c")
    box(0.2, top + 0.65, "the word's\nnumbers", WORD_COLOR, height=0.9)
    box(0.2, top - 0.75, "the position\npattern", POSITION_COLOR, height=0.9)
    box(3.2, top - 0.05, "add them into\none list", "#e5e7eb", height=1.1)
    box(6.2, top - 0.05, "learned conversion\n(makes the query\nor the key)", "#fecaca", width=2.7, height=1.1, edge="#b91c1c", dashed=True)
    box(10.0, top - 0.05, "compare\nquery . key", "#e5e7eb", height=1.1)
    box(12.9, top - 0.05, "score", "#e5e7eb", width=1.4, height=1.1)
    arrow((2.5, top + 1.1), (3.2, top + 0.6))
    arrow((2.5, top - 0.3), (3.2, top + 0.3))
    arrow((5.5, top + 0.5), (6.2, top + 0.5))
    arrow((8.9, top + 0.5), (10.0, top + 0.5))
    arrow((12.3, top + 0.5), (12.9, top + 0.5))
    axis.text(7.55, top - 0.45, "position is twisted together with the word,\nby numbers that were learned for the word", ha="center", va="top", fontsize=11, color="#b91c1c")
    axis.text(12.4, top - 0.45, "the gap is only one\ningredient of the score", ha="center", va="top", fontsize=11, color="#b91c1c")

    axis.text(0.1, 3.55, "B. Turn the query and key after the conversion (RoPE)", fontsize=14, fontweight="bold", color="#15803d")
    box(0.2, bottom, "the word's\nnumbers", WORD_COLOR, height=1.1)
    box(3.2, bottom, "learned conversion\n(makes the query\nor the key)", "#e5e7eb", width=2.7, height=1.1)
    box(6.7, bottom, "turn each pair of\nnumbers by an angle\nthat grows with position", "#bbf7d0", width=2.9, height=1.1, edge="#15803d")
    box(10.4, bottom, "compare\nquery . key", "#e5e7eb", height=1.1)
    box(12.9, bottom, "score", "#e5e7eb", width=1.4, height=1.1)
    arrow((2.5, bottom + 0.55), (3.2, bottom + 0.55))
    arrow((5.9, bottom + 0.55), (6.7, bottom + 0.55))
    arrow((9.6, bottom + 0.55), (10.4, bottom + 0.55))
    arrow((12.7, bottom + 0.55), (12.9, bottom + 0.55))
    axis.text(8.15, bottom - 0.15, "the position is applied last, so nothing learned can twist it", ha="center", va="top", fontsize=11, color="#15803d")
    axis.text(12.9, bottom - 0.15, "depends on the words\nand on the gap, cleanly", ha="center", va="top", fontsize=11, color="#15803d")
    plt.show()


def plot_same_gap_scores(additive_scores, rope_scores, gap: int) -> None:
    """The same word at every seat: scores for every pair of seats, and the scores along one fixed gap."""
    additive, rope = _array(additive_scores), _array(rope_scores)
    count = len(additive)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for axis, matrix, title in [(axes[0], additive, "A. add position first,\nthen convert"),
                                (axes[1], rope, "B. convert first,\nthen turn by position")]:
        limit = np.abs(matrix).max()
        axis.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.plot([i + gap for i in range(count - gap)], range(count - gap), "o", color="black", ms=5, label=f"pairs with gap {gap}")
        axis.set(xlabel="seat of the word being looked at (key)", ylabel="seat of the asking word (query)", title=title)
        axis.title.set_fontsize(12)
        axis.legend(loc="lower left", fontsize=9.5, framealpha=0.9)
    starts = np.arange(count - gap)
    axes[2].plot(starts, [additive[i, i + gap] for i in starts], "o-", color="#b91c1c", lw=2.2, label="A. position added first")
    axes[2].plot(starts, [rope[i, i + gap] for i in starts], "o-", color="#15803d", lw=2.2, label="B. position turned in after")
    axes[2].set(xlabel="where the pair sits in the sentence", ylabel="score",
                title=f"Same gap of {gap} seats, slid along the sentence:\nshould the score change?")
    axes[2].title.set_fontsize(12)
    axes[2].legend(fontsize=10.5)
    axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_same_gap_arrows(add_first, turn_after, firsts: Sequence[int], gap: int) -> None:
    """One query arrow and one key arrow per place: the same gap slid along the sentence, scored two ways."""
    rows = [("A. add position first,\nthen convert", add_first), ("B. convert first,\nthen turn by position", turn_after)]
    reach = 1.2 * max(np.linalg.norm(_array(arrow)) for _, pairs in rows for pair in pairs for arrow in pair)
    fig, axes = plt.subplots(2, len(firsts), figsize=(4.4 * len(firsts), 8.8))
    for row, (label, pairs) in enumerate(rows):
        for column, (first, (query, key)) in enumerate(zip(firsts, pairs)):
            axis = axes[row, column]
            query, key = _array(query), _array(key)
            axis.axhline(0, color="#cbd5e1", lw=1)
            axis.axvline(0, color="#cbd5e1", lw=1)
            for arrow, color, name in [(query, SINE_COLOR, "query"), (key, COSINE_COLOR, "key")]:
                axis.annotate("", xy=arrow, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 3.2})
                axis.text(*(arrow * 1.12), name, color=color, fontsize=13, fontweight="bold", ha="center", va="center")
            axis.set(xlim=(-reach, reach), ylim=(-reach, reach), aspect="equal", xticks=[], yticks=[])
            angle = math.degrees(math.acos(np.clip(query @ key / (np.linalg.norm(query) * np.linalg.norm(key)), -1, 1)))
            axis.set_title(f"seats {first} and {first + gap}\nangle between them {angle:.0f}°, score {query @ key:+.2f}", fontsize=14)
            if column == 0:
                axis.set_ylabel(label, fontsize=14)
    fig.suptitle(f"The same gap of {gap} seats, at three places in the sentence", fontsize=16)
    plt.tight_layout()
    plt.show()


def plot_shared_hand_values(periods: Sequence[int], num_positions: int, focus: int) -> None:
    """Rows of colour strips, one per hand: positions with the same colour sit at the same place on that hand."""
    hands = len(periods)
    fig, axis = plt.subplots(figsize=(16, 1.0 * hands + 3.4))
    rows = hands + 1
    agree = np.ones(num_positions, dtype=bool)
    for row, period in enumerate(periods):
        place = (np.arange(num_positions) % period) / period  # 0 to 1 = once round the dial
        same = np.isclose(place, place[focus]) | np.isclose(abs(place - place[focus]), 1)
        agree &= same
        for position in range(num_positions):
            axis.add_patch(Rectangle((position, rows - 1 - row), 0.92, 0.82, facecolor=plt.cm.hsv(place[position]),
                                     edgecolor="black" if same[position] else "none", lw=3 if same[position] else 0))
        axis.text(-0.7, rows - 1 - row + 0.41, f"hand that turns once\nevery {period} positions", ha="right", va="center", fontsize=11)
    for position in range(num_positions):
        axis.add_patch(Rectangle((position, 0), 0.92, 0.82, facecolor="#111827" if agree[position] else "#f3f4f6",
                                 edgecolor="none"))
    axis.text(-0.7, 0.41, "all hands agree\non position " + str(focus), ha="right", va="center", fontsize=11, fontweight="bold")
    for position in range(0, num_positions, 5):
        axis.text(position + 0.46, rows + 0.05, str(position), ha="center", fontsize=11)
    axis.text(num_positions / 2, rows + 0.7, f"Colour = where the hand points. Black outline = same place as position {focus}",
              ha="center", fontsize=13, fontweight="bold")
    axis.set(xlim=(-9, num_positions + 0.5), ylim=(-0.1, rows + 1.2))
    axis.axis("off")
    plt.show()


def plot_real_size_hands(periods: Sequence[float], window: int, focus_hand: int, focus_curve: Sequence[float],
                         marked: Sequence[int]) -> None:
    """Left: one slow hand's cosine over the first positions. Right: how long each hand takes to come round."""
    curve = _array(focus_curve)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    axes[0].plot(curve, color=COSINE_COLOR, lw=2.2)
    for position in marked:
        axes[0].scatter(position, curve[position], s=90, color="#dc2626", zorder=3)
    early = [position for position in marked if position < 50]
    axes[0].text(45, 0.62, "positions " + ", ".join(map(str, early)) + " score\n" + ", ".join(f"{curve[p]:+.2f}" for p in early),
                 color="#dc2626", fontsize=11)
    for position in marked:
        if position >= 50:
            axes[0].annotate(f"position {position}", (position, curve[position]), xytext=(position - 45, 1.12), fontsize=11, color="#dc2626")
    axes[0].set(xlabel="position", ylabel=f"feature d{2 * focus_hand + 1} (cosine of hand {focus_hand})",
                title=f"One slow hand: positions 1, 10 and 20 all sit near the top,\nthe next hill is about {periods[focus_hand]:.0f} positions later",
                ylim=(-1.25, 1.25))
    axes[0].title.set_fontsize(12)
    axes[0].grid(alpha=0.3)
    axes[1].scatter(range(len(periods)), periods, s=18, color="#6b7280")
    axes[1].scatter([focus_hand], [periods[focus_hand]], s=120, color=COSINE_COLOR, zorder=3)
    axes[1].axhline(window, color="#dc2626", ls="--", lw=2)
    inside = int(np.sum(np.asarray(periods) < window))
    axes[1].text(len(periods) * 0.02, window * 1.25, f"window of {window:,} positions", color="#dc2626", fontsize=11)
    axes[1].set(yscale="log", xlabel="hand number (0 = fastest)", ylabel="positions per full turn",
                title=f"{len(periods)} hands: {inside} come round inside the window,\n{len(periods) - inside} are slower than the window")
    axes[1].title.set_fontsize(12)
    axes[1].grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.show()


_PLAYER_STYLE = """
#{id} .ctl{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 0;font-family:sans-serif;}}
#{id} button{{min-width:92px;padding:6px 12px;font-size:14px;cursor:pointer;}}
#{id} input[type=range]{{flex:1 1 220px;min-width:180px;}}
#{id} .count{{min-width:8ch;font-family:monospace;font-size:14px;}}
#{id} .note{{font:12px sans-serif;color:#6b7280;}}
#{id} img{{max-width:100%;height:auto;display:block;}}
"""


def frame_player_html(frames: Sequence[str], interval_ms: int = 400, frames_are_images: bool = True) -> str:
    """Return a self-contained HTML player: Play/Pause, Step back, Step forward, speed and a frame slider.

    `frames` are image data URIs (or inline SVG/HTML snippets when `frames_are_images` is False).
    There are no icon fonts, no network requests and no widget libraries: only plain words and inline JavaScript.
    """
    panel = "player-" + uuid.uuid4().hex
    payload = json.dumps(list(frames)).replace("<", "\\u003c")
    return f"""
<div id="{panel}" style="max-width:960px;">
<style>{_PLAYER_STYLE.format(id=panel)}</style>
<div class="stage"></div>
<div class="ctl">
  <button type="button" data-play>Play</button>
  <button type="button" data-back>Step back</button>
  <button type="button" data-next>Step forward</button>
  <input type="range" min="0" max="{len(frames) - 1}" value="0" step="1" data-slider aria-label="frame">
  <span class="count" data-count></span>
  <button type="button" data-slower>Slower</button>
  <button type="button" data-faster>Faster</button>
</div>
<div class="note">Buttons do nothing? Trust the notebook (Command Palette: "Jupyter: Trust Notebook") and run this cell again.</div>
<script type="application/json" data-frames>{payload}</script>
<script>
(() => {{
  const root = document.getElementById("{panel}");
  const frames = JSON.parse(root.querySelector("[data-frames]").textContent);
  const asImage = {str(frames_are_images).lower()};
  const stage = root.querySelector(".stage");
  const slider = root.querySelector("[data-slider]");
  const count = root.querySelector("[data-count]");
  const play = root.querySelector("[data-play]");
  let index = 0, delay = {interval_ms}, timer = null;
  function show(i) {{
    index = (i + frames.length) % frames.length;
    if (asImage) {{ stage.innerHTML = '<img alt="animation frame">'; stage.firstChild.src = frames[index]; }}
    else {{ stage.innerHTML = frames[index]; }}
    slider.value = index;
    count.textContent = (index + 1) + " / " + frames.length;
  }}
  function stop() {{ if (timer) clearInterval(timer); timer = null; play.textContent = "Play"; }}
  function start() {{
    if (timer) clearInterval(timer);
    timer = setInterval(() => {{ if (!root.isConnected) {{ stop(); return; }} show(index + 1); }}, delay);
    play.textContent = "Pause";
  }}
  play.onclick = () => timer ? stop() : start();
  root.querySelector("[data-back]").onclick = () => {{ stop(); show(index - 1); }};
  root.querySelector("[data-next]").onclick = () => {{ stop(); show(index + 1); }};
  slider.oninput = () => {{ stop(); show(parseInt(slider.value, 10)); }};
  root.querySelector("[data-slower]").onclick = () => {{ delay = Math.min(delay * 1.5, 3000); if (timer) start(); }};
  root.querySelector("[data-faster]").onclick = () => {{ delay = Math.max(delay / 1.5, 60); if (timer) start(); }};
  show(0);
  start();
}})();
</script>
</div>"""


def _frames_from_jshtml(jshtml: str) -> tuple[list[str], int]:
    frames = re.findall(r'frames\[\d+\] = "([^"]*)"', jshtml)
    frames = [frame.replace("\\\n", "") for frame in frames]  # matplotlib wraps long strings with a backslash
    found = re.search(r"new Animation\(frames, img_id, slider_id, ([\d.]+),", jshtml)
    return frames, int(float(found.group(1))) if found else 400


def show_with_controls(animate: Callable, *arguments) -> None:
    """Run one of attention_visuals' animation functions, but show its frames in the plain-word player.

    The original function is untouched: its animation HTML is caught on the way to the screen,
    the same frames are lifted out and handed to `frame_player_html`.
    """
    caught = []
    original_display = attention_visuals.display
    attention_visuals.display = lambda shown, *a, **k: caught.append(getattr(shown, "data", shown))
    try:
        animate(*arguments)
    finally:
        attention_visuals.display = original_display
    for shown in caught:
        frames, interval = _frames_from_jshtml(shown if isinstance(shown, str) else "")
        if frames:
            display({"text/html": frame_player_html(frames, interval)}, raw=True)
        else:
            display({"text/html": html.escape("No frames found in the animation output.")}, raw=True)
