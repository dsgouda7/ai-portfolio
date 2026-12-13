"""Section 6's experiments as simple SVG animations: how stretched scores and wide vectors behave.

The notebook only passes in its numbers and draws; the measuring lives here so the lesson can
focus on what the numbers do.
"""

from collections.abc import Sequence
import math

from IPython.display import display
import numpy as np
import torch
from torch import Tensor

from lib.attention_slices import _animation_html, _svg, _text


OPTIONS = ("no scaling", "divide by sqrt(width)", "divide by width")
_OPTION_COLORS = {"no scaling": "#f87171", "divide by sqrt(width)": "#4ade80",
                  "divide by width": "#94a3b8"}
_BLUE, _AMBER, _MUTED = "#38bdf8", "#fbbf24", "#94a3b8"


def room_to_move(weights: Tensor) -> float:
    """How much weights can still respond to a nudge: p x (1 - p), added up."""
    return float((weights * (1 - weights)).sum())


def stretch_effects(scores: Tensor, stretches: Sequence[float]) -> list[dict]:
    """Softmax of the same scores pulled `stretch` times further apart."""
    effects = []
    for stretch in stretches:
        weights = torch.softmax(scores * stretch, dim=0)
        effects.append({"stretch": float(stretch), "weights": weights,
                        "room": room_to_move(weights)})
    return effects


def measure_width_effects(
    widths: Sequence[int], seed: int, size_trials: int = 1000,
    option_trials: int = 1500, num_keys: int = 12,
) -> dict:
    """Typical random score size, and top weight and room to move for three scaling options."""
    generator = torch.Generator().manual_seed(seed)
    typical = []
    for width in widths:
        seen = []
        for _ in range(size_trials):
            query = torch.randn(width, generator=generator)
            key = torch.randn(width, generator=generator)
            seen.append((query @ key).item())
        typical.append(float(np.std(seen)))  # the typical distance from zero

    generator.manual_seed(seed)
    top = {option: [] for option in OPTIONS}
    room = {option: [] for option in OPTIONS}
    for width in widths:
        divisors = {"no scaling": 1.0, "divide by sqrt(width)": math.sqrt(width),
                    "divide by width": float(width)}
        totals = {option: [0.0, 0.0] for option in OPTIONS}
        for _ in range(option_trials):
            query = torch.randn(width, generator=generator)
            keys = torch.randn(num_keys, width, generator=generator)
            scores = keys @ query  # one score per key
            for option, divisor in divisors.items():
                weights = torch.softmax(scores / divisor, dim=0)
                totals[option][0] += weights.max().item()
                totals[option][1] += room_to_move(weights)
        for option in OPTIONS:
            top[option].append(totals[option][0] / option_trials)
            room[option].append(totals[option][1] / option_trials)
    return {"widths": list(widths), "typical": typical, "top": top, "room": room,
            "num_keys": num_keys, "trials": option_trials}


def _stretch_svg(tokens: Sequence[str], effect: dict, highlight: int) -> str:
    stretch, weights = effect["stretch"], effect["weights"].numpy()
    title = "cat's attention when its scores are stretched"
    knob = 210 + (stretch - 1) / 7 * 480
    parts = [_text(32, 30, title, size=20), _text(32, 78, "stretch", color=_AMBER),
             '<line x1="210" y1="72" x2="690" y2="72" stroke="#475569" stroke-width="6" '
             'stroke-linecap="round"/>',
             f'<circle cx="{knob:.1f}" cy="72" r="11" fill="{_AMBER}" data-role="knob" '
             f'data-stretch="{stretch:g}"/>',
             _text(720, 78, f"x{stretch:g}", "stretch-text", _AMBER)]
    for index, (token, weight) in enumerate(zip(tokens, weights)):
        y = 135 + index * 38
        color = _AMBER if index == highlight else _BLUE
        parts.append(_text(32, y + 19, token, color=color))
        parts.append(f'<rect x="120" y="{y}" width="{weight * 520:.1f}" height="26" fill="{color}" '
                     f'data-role="bar-{index}" data-weight="{weight:.4f}"/>')
        parts.append(_text(660, y + 19, f"{weight:.3f}", f"weight-{index}", color))
    parts.append(_text(32, 375, f"room to move: {effect['room']:.3f}", "room", _MUTED, 16))
    parts.append(_text(32, 405, "Same words, same order. Only the size of the numbers changed.",
                       "caption", _MUTED, 16))
    return _svg(title, 430, parts)


def show_stretched_scores(
    tokens: Sequence[str], scores: Tensor, stretches: Sequence[float],
) -> None:
    """Animate softmax weights as the same scores are stretched further apart."""
    highlight = tokens.index("cat")
    frames = [_stretch_svg(tokens, effect, highlight)
              for effect in stretch_effects(scores.detach(), stretches)]
    if not frames:
        raise ValueError("The stretch animation needs at least one stretch.")
    display({"text/html": _animation_html(frames), "image/svg+xml": frames[-1]}, raw=True)


def _width_svg(result: dict, index: int) -> str:
    width = result["widths"][index]
    title = f"Random vectors with {width} numbers each"
    parts = [_text(32, 30, title, size=20),
             _text(32, 70, f"typical score size: {result['typical'][index]:.1f}   "
                           f"(square root of the width: {math.sqrt(width):.1f})",
                   "typical", _AMBER, 17),
             '<line x1="331.7" y1="112" x2="331.7" y2="300" stroke="#64748b" '
             'stroke-dasharray="4 3"/>',
             _text(340, 104, "1/12: every key gets the same weight", color=_MUTED, size=13)]
    for row, option in enumerate(OPTIONS):
        y = 135 + row * 60
        color = _OPTION_COLORS[option]
        top, room = result["top"][option][index], result["room"][option][index]
        parts.append(_text(32, y + 5, option, color=color))
        parts.append(f'<rect x="300" y="{y - 14}" width="{top * 380:.1f}" height="28" fill="{color}" '
                     f'data-role="bar-{row}" data-top="{top:.4f}"/>')
        parts.append(_text(700, y + 5, f"top weight {top:.3f}", f"top-{row}", color, 17))
        parts.append(_text(345, y + 34, f"room to move {room:.2f}", f"room-{row}", _MUTED, 13))
    parts.append(_text(32, 345, f"Top weight: how much attention the biggest key gets, averaged over "
                                f"{result['trials']:,} random trials", "caption", _MUTED, 14))
    parts.append(_text(32, 367, f"with {result['num_keys']} keys to choose from. Random vectors mean "
                                "nothing, so a steady top weight is the goal.", "caption2", _MUTED, 14))
    return _svg(title, 392, parts)


def show_width_effects(widths: Sequence[int], seed: int) -> dict:
    """Animate score size and top weight as random vectors get wider; returns the measurements."""
    result = measure_width_effects(widths, seed)
    frames = [_width_svg(result, index) for index in range(len(result["widths"]))]
    display({"text/html": _animation_html(frames), "image/svg+xml": frames[-1]}, raw=True)
    return result
