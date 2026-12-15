"""Minimal SVG animations of recorded attention results; no raster frames or moving boxes."""

from collections.abc import Sequence
from html import escape
import json
import uuid

from IPython.display import display
import numpy as np
import torch
from torch import Tensor


_COLORS = ("#38bdf8", "#fbbf24")
_TEXT, _MUTED = "#e2e8f0", "#94a3b8"


def _text(x: int, y: int, value: str, role: str = "", color: str = _TEXT,
          size: int = 18, anchor: str = "start") -> str:
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}" data-role="{escape(role, quote=True)}">'
            f'{escape(value)}</text>')


def _vector(values: np.ndarray) -> str:
    return "[" + ", ".join(f"{value:.2f}" for value in values) + "]"


def _joined(slices: np.ndarray, placed: Sequence[bool], y: int) -> str:
    parts = [_text(32, y, "joined")]
    parts.append(f'<text x="150" y="{y}" fill="{_TEXT}" font-size="18">[ ')
    for head, color in enumerate(_COLORS):
        entries = (", ".join(f"{value:5.2f}" for value in slices[head])
                   if placed[head] else ", ".join("_____" for _ in slices[head]))
        parts.append(
            f'<tspan fill="{color}" data-role="joined-{"AB"[head]}">'
            f'{escape(entries)}</tspan>'
        )
        if head == 0:
            parts.append(" | ")
    parts.append(" ]</text>")
    return "".join(parts)


def _svg(title: str, height: int, parts: Sequence[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {height}" '
        f'width="900" height="{height}" role="img" aria-label="{escape(title, quote=True)}">'
        f'<title>{escape(title)}</title>'
        f'<rect width="900" height="{height}" fill="#1a1a2e"/>'
        '<g font-family="Consolas, monospace">'
        + "".join(parts) + "</g></svg>"
    )


def _animation_html(frames: Sequence[str]) -> str:
    panel_id = "slice-" + uuid.uuid4().hex
    payload = json.dumps(list(frames)).replace("<", "\\u003c")
    return f"""
<div id="{panel_id}" data-slice-animation style="max-width:900px;width:100%;">
  <style>
    #{panel_id} svg {{display:block;width:100%;height:auto;}}
    #{panel_id} .controls {{display:flex;gap:8px;align-items:center;padding:8px 0;}}
    #{panel_id} button {{min-width:84px;padding:6px 10px;cursor:pointer;}}
    #{panel_id} [data-count] {{min-width:7ch;font-family:monospace;}}
  </style>
  <div data-frame>{frames[-1]}</div>
  <div class="controls">
    <button type="button" data-toggle>Play</button>
    <button type="button" data-previous>Previous</button>
    <button type="button" data-next>Next</button>
    <span data-count aria-live="polite"></span>
  </div>
  <script type="application/json" data-frames>{payload}</script>
  <script>
  (() => {{
    const root = document.getElementById("{panel_id}");
    const frames = JSON.parse(root.querySelector("[data-frames]").textContent);
    const toggle = root.querySelector("[data-toggle]");
    let index = 0;
    let timer = null;
    function show() {{
      root.querySelector("[data-frame]").innerHTML = frames[index];
      root.querySelector("[data-count]").textContent = `${{index + 1}} / ${{frames.length}}`;
      root.dataset.frameIndex = index;
    }}
    function stop() {{
      clearInterval(timer);
      timer = null;
      toggle.textContent = "Play";
    }}
    function play() {{
      timer = setInterval(() => {{
        if (!root.isConnected) {{ stop(); return; }}
        index = (index + 1) % frames.length;
        show();
      }}, 1400);
      toggle.textContent = "Pause";
    }}
    toggle.onclick = () => timer === null ? play() : stop();
    root.querySelector("[data-previous]").onclick = () => {{
      stop(); index = (index + frames.length - 1) % frames.length; show();
    }};
    root.querySelector("[data-next]").onclick = () => {{
      stop(); index = (index + 1) % frames.length; show();
    }};
    show();
    play();
  }})();
  </script>
</div>"""


def _mixing_svg(
    title: str, weights: np.ndarray, values: np.ndarray,
    messages: np.ndarray, partials: np.ndarray, stage: int,
) -> str:
    parts = [
        _text(32, 30, title, size=20),
        _text(32, 68, f"V: cat {_vector(values[0])}; mat {_vector(values[1])}"),
    ]
    for head, color in enumerate(_COLORS):
        x, name = 150 + head * 360, "AB"[head]
        parts.append(_text(x, 108, f"Head {name}: slots {head * 2 + 1}-{head * 2 + 2}",
                           color=color))
        for source, token in enumerate(["cat", "mat"]):
            y = 152 + source * 44
            if head == 0:
                parts.append(_text(32, y, token))
            message = _vector(messages[head, source]) if stage > source else "not added"
            parts.append(_text(
                x, y, f"{weights[head, source]:.4f} x V = {message}",
                f"message-{name}-{token}", color,
            ))
        result = _vector(partials[min(stage, 2), head]) if stage else "not added"
        parts.append(_text(x, 244, result, f"sum-{name}", color))
    parts.append(_text(32, 244, "sum"))
    parts.append(_joined(partials[-1], [stage >= 3, stage >= 4], 306))
    captions = [
        "One source weight scales every entry inside that head.",
        "Add cat's weighted vector inside each head.",
        "Add mat's weighted vector to matching entries inside each head.",
        "Keep A's complete result in the first two joined slots.",
        "Keep B's complete result in the next two joined slots.",
        "Join the slices, do not average them. Output mixing comes next.",
    ]
    parts.append(_text(32, 362, captions[stage], "caption", _MUTED, 16))
    return _svg(title, 390, parts)


def show_mixing_slices(
    titles: Sequence[str], weights: Tensor, source_values: Tensor,
    messages: Tensor, partial_slices: Tensor,
) -> None:
    """Show fixed rows changing from source contributions to complete joined slices."""
    arrays = [tensor.detach().cpu().numpy()
              for tensor in [weights, source_values, messages, partial_slices]]
    weight_values, values, message_values, partials = arrays
    frames = [
        _mixing_svg(title, weight_values[case], values, message_values[case],
                    partials[case], stage)
        for case, title in enumerate(titles)
        for stage in range(6)
    ]
    if not frames:
        raise ValueError("The slice animation needs at least one recorded example.")
    display({"text/html": _animation_html(frames), "image/svg+xml": frames[-1]}, raw=True)

def record_slice_messages(values: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """Scale each source vector by each head's weight, then add them up one source at a time."""
    messages = []
    for head in range(len(weights)):
        weighted_vectors = []
        for source in range(len(values)):
            weighted_vectors.append(weights[head, source] * values[source])
        messages.append(torch.stack(weighted_vectors))
    messages = torch.stack(messages)

    partial_slices = [torch.zeros_like(messages[:, 0])]
    for source in range(len(values)):
        partial_slices.append(partial_slices[-1] + messages[:, source])
    return messages, torch.stack(partial_slices)


def show_slice_recipes(head_a_weights: Tensor, head_b_weights: Tensor, values: Tensor) -> None:
    """Compare one recipe shared by both slices with a separate recipe for each slice."""
    titles = ["One recipe across both slices", "Different recipes in different slices"]
    weights = torch.stack([
        head_a_weights.repeat(2, 1),
        torch.stack([head_a_weights, head_b_weights]),
    ])
    messages, partial_slices = [], []
    for recipe in weights:
        recorded_messages, recorded_partials = record_slice_messages(values, recipe)
        messages.append(recorded_messages)
        partial_slices.append(recorded_partials)
    messages, partial_slices = torch.stack(messages), torch.stack(partial_slices)

    # One shared recipe over a four-entry value row must equal the two identical slices.
    four_entry_values = torch.cat([values, values], dim=1)
    torch.testing.assert_close(partial_slices[0, -1].reshape(-1),
                               head_a_weights @ four_entry_values)
    for title, steps in zip(titles, partial_slices):
        print(title, "-> joined row:", steps[-1].reshape(-1))
    show_mixing_slices(titles, weights, values, messages, partial_slices)



def _head_svg(
    tokens: Sequence[str], query: int, weights: np.ndarray, results: np.ndarray,
) -> str:
    title = f"Query: {tokens[query]} (position {query})"
    parts = [_text(32, 30, title, size=20), _text(32, 94, "source")]
    width = results.shape[1]
    result_y = 136 + len(tokens) * 28 + 28
    for head, color in enumerate(_COLORS):
        x, name = 150 + head * 360, "AB"[head]
        parts.append(_text(x, 94, f"Head {name}: slots {head * width + 1}-{(head + 1) * width}",
                           color=color))
        for source, token in enumerate(tokens):
            y = 136 + source * 28
            if head == 0:
                parts.append(_text(32, y, f"{source}: {token}"))
            parts.append(_text(x, y, f"{weights[head, source]:.3f}",
                               f"weight-{name}-{source}", color))
        parts.append(_text(x, result_y, _vector(results[head]), f"sum-{name}", color))
    parts.append(_text(32, result_y, "result"))
    parts.append(_joined(results, [True, True], result_y + 48))
    parts.append(_text(32, result_y + 108,
                       "Untrained views: these routes are not learned semantic roles.",
                       "caption", _MUTED, 16))
    return _svg(title, result_y + 136, parts)


def show_head_slices(tokens: Sequence[str], weights: Tensor, results: Tensor) -> None:
    """Visit each query with a simple table of its recorded weights and result slices."""
    weight_values, result_values = [tensor.detach().cpu().numpy() for tensor in [weights, results]]
    frames = [_head_svg(tokens, query, weight_values[:, query], result_values[:, query])
              for query in range(len(tokens))]
    if not frames:
        raise ValueError("The head animation needs at least one asking token.")
    display({"text/html": _animation_html(frames), "image/svg+xml": frames[-1]}, raw=True)


_BAR_WIDTH, _BAR_STEP, _BAR_LEFT = 50, 70, 180
_BASELINE, _MAX_BAR = 330, 150


def _knob_svg(value: np.ndarray, knobs: Sequence[float], title: str) -> str:
    """Draw one bar per value entry; each knob scales its own group of bars."""
    width, groups = len(value), len(knobs)
    if width % groups:
        raise ValueError("The number of value entries must divide evenly among the knobs.")
    per_group = width // groups
    scale = _MAX_BAR / float(value.max())
    parts = [_text(32, 30, title, size=20)]
    for group, knob in enumerate(knobs):
        color = _COLORS[group] if groups > 1 else _COLORS[0]
        y = 78 + group * 36
        label = "cat's weight" if groups == 1 else f"Head {'AB'[group]} knob"
        parts.append(_text(32, y, label, color=color))
        parts.append(f'<line x1="210" y1="{y - 6}" x2="690" y2="{y - 6}" stroke="#475569" '
                     'stroke-width="6" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{210 + knob * 480:.1f}" cy="{y - 6}" r="11" fill="{color}" '
                     f'data-role="knob-{group}" data-weight="{knob:.4f}"/>')
        parts.append(_text(720, y, f"{knob:.3f}", f"knob-text-{group}", color))
    for index, entry in enumerate(value):
        group = index // per_group
        color = _COLORS[group] if groups > 1 else _COLORS[0]
        x = _BAR_LEFT + index * _BAR_STEP
        full, height = entry * scale, entry * knobs[group] * scale
        parts.append(f'<rect x="{x}" y="{_BASELINE - full:.1f}" width="{_BAR_WIDTH}" '
                     f'height="{full:.1f}" fill="none" stroke="#64748b" '
                     'stroke-dasharray="4 3"/>')
        parts.append(f'<rect x="{x}" y="{_BASELINE - height:.1f}" width="{_BAR_WIDTH}" '
                     f'height="{height:.1f}" fill="{color}" data-role="bar-{index}" '
                     f'data-height="{height:.2f}" data-full="{full:.2f}"/>')
        parts.append(_text(x + _BAR_WIDTH // 2, _BASELINE + 28,
                           f"{entry * knobs[group]:.2f}", f"bar-text-{index}", color,
                           16, "middle"))
        parts.append(_text(x + _BAR_WIDTH // 2, _BASELINE + 54, f"slot {index + 1}",
                           size=13, color=_MUTED, anchor="middle"))
    parts.append(_text(32, _BASELINE + 28, "scaled", color=_MUTED, size=16))
    caption = (f"One knob: all {width} bars move together. Dashed outline = the original vector."
               if groups == 1 else
               "Two knobs: each slice follows its own knob. Dashed outline = the original vector.")
    parts.append(_text(32, _BASELINE + 98, caption, "caption", _MUTED, 16))
    return _svg(title, _BASELINE + 120, parts)


def show_knobs(value: Tensor, knob_sets: Sequence[Sequence[float]], title: str) -> None:
    """Show a value vector scaled by one knob, or by one knob per equal slice."""
    entries = value.detach().cpu().numpy()
    frames = [_knob_svg(entries, tuple(float(knob) for knob in knobs), title)
              for knobs in knob_sets]
    if not frames:
        raise ValueError("The knob animation needs at least one setting.")
    display({"text/html": _animation_html(frames), "image/svg+xml": frames[-1]}, raw=True)
