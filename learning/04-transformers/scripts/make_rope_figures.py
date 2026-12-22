"""Draw how RoPE turns query and key numbers, using torchtune's own RotaryPositionalEmbeddings.

Run from anywhere:
    python scripts/make_rope_figures.py [--out IMAGE_DIR]

Part 2 reuses torchtune's RoPE instead of writing the rotation by hand. This script only
shows what that ready-made part does: it feeds it real numbers (a head of 16, like Part 5's
encoder-decoder), then draws what comes out. Nothing here is retyped by hand.
"""

import argparse
import contextlib
import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

with contextlib.redirect_stderr(io.StringIO()):  # torchtune may print a harmless Triton warning
    from torchtune.modules import RotaryPositionalEmbeddings


LESSON = Path(__file__).resolve().parents[1]
HEAD_WIDTH = 16   # numbers per head in Part 5's encoder-decoder (d_model 64, 4 heads)
PAIRS = HEAD_WIDTH // 2
FIGURE_FILENAMES = ["02-rope-turns-pairs.png", "02-rope-dot-product-gap.png"]

rope = RotaryPositionalEmbeddings(dim=HEAD_WIDTH)


def rotate_same_vector_everywhere(vector: torch.Tensor, places: int) -> torch.Tensor:
    """Put the same vector at every place in a line, let RoPE turn it, and return (places, HEAD_WIDTH)."""
    line = vector.reshape(1, 1, 1, HEAD_WIDTH).repeat(1, places, 1, 1)
    return rope(line)[0, :, 0, :]


def turning_speed(pair: int) -> float:
    """Radians per token for one pair (torchtune's rule: 10000 ** (-2 * pair / width))."""
    return 10000 ** (-2 * pair / HEAD_WIDTH)


def pair_after_turning(pair: int, places: int, raw=(1.6, 0.6)) -> torch.Tensor:
    """Where one pair's two numbers end up at each place; the other 14 numbers are left at zero."""
    vector = torch.zeros(HEAD_WIDTH)
    vector[2 * pair], vector[2 * pair + 1] = raw
    return rotate_same_vector_everywhere(vector, places)[:, 2 * pair: 2 * pair + 2]


def scores_with_and_without_turning(query: torch.Tensor, key: torch.Tensor, places: int):
    """Score every query place against every key place: raw dot products vs after RoPE."""
    plain = float(query @ key) * torch.ones(places, places)
    turned = rotate_same_vector_everywhere(query, places) @ rotate_same_vector_everywhere(key, places).T
    return plain, turned


def example_query_and_key() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(5)
    return torch.randn(HEAD_WIDTH, generator=generator), torch.randn(HEAD_WIDTH, generator=generator)


def check_what_the_figures_claim() -> None:
    """Fail loudly if torchtune's RoPE ever stops doing what the notebook text says."""
    query, key = example_query_and_key()
    places = 8
    turned_query = rotate_same_vector_everywhere(query, places)
    assert torch.allclose(turned_query.norm(dim=1), query.norm().expand(places), atol=1e-5)  # turning keeps length
    plain, turned = scores_with_and_without_turning(query, key, places)
    assert torch.allclose(turned.diagonal(), plain.diagonal(), atol=1e-5)  # gap 0 keeps the content match
    for gap in range(-places + 1, places):
        diagonal = turned.diagonal(gap)
        assert torch.allclose(diagonal, diagonal[0].expand_as(diagonal), atol=1e-5)  # same gap, same score
    angles = [math.atan2(float(pair_after_turning(pair, 2)[1, 1]), float(pair_after_turning(pair, 2)[1, 0]))
              - math.atan2(0.6, 1.6) for pair in range(PAIRS)]
    assert np.allclose(angles, [turning_speed(pair) for pair in range(PAIRS)], atol=1e-5)  # speeds as described


def save(figure, out: Path, filename: str) -> Path:
    figure.tight_layout()
    path = out / filename
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)
    return path


def draw_hand(axis, pair: int, places, title: str) -> None:
    ends = pair_after_turning(pair, int(max(places)) + 1)[list(places)].numpy()
    length = float(np.hypot(*ends[0]))
    axis.add_patch(plt.Circle((0, 0), length, fill=False, linestyle="--", color="#9ca3af"))
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(places)))
    for place, (horizontal, vertical), color in zip(places, ends, colors):
        axis.annotate("", xy=(horizontal, vertical), xytext=(0, 0),
                      arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
        axis.text(horizontal * 1.2, vertical * 1.2, str(place), color=color, ha="center", va="center", fontsize=11,
                  fontweight="bold")
    limit = length * 1.45
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xticks=[], yticks=[])
    axis.set_title(title, fontsize=10)


def rope_turns_pairs(out: Path) -> Path:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    draw_hand(axes[0], 0, [0, 1, 2, 3, 4, 5],
              f"Fast hand (pair 0): turns {turning_speed(0):.2f} rad per token\nlabels are token places")
    draw_hand(axes[1], 2, [0, 5, 10, 15, 20, 25, 30],
              f"Slow hand (pair 2): turns {turning_speed(2):.2f} rad per token\nlabels are token places")
    speeds = [turning_speed(pair) for pair in range(PAIRS)]
    axes[2].bar(range(PAIRS), speeds, color="#2a6f97")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("pair (two of the head's 16 numbers)")
    axes[2].set_ylabel("radians turned per token (log scale)")
    axes[2].set_xticks(range(PAIRS))
    axes[2].set_title("A head of 16 numbers = 8 hands,\nfrom a fast second hand to a very slow hour hand", fontsize=10)
    figure.suptitle("RoPE turns each pair of a query or key by an angle that grows with the token's place; "
                    "arrows keep their length", fontsize=11)
    return save(figure, out, FIGURE_FILENAMES[0])


def rope_dot_product_gap(out: Path) -> Path:
    places = 6
    query, key = example_query_and_key()
    plain, turned = scores_with_and_without_turning(query, key, places)
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    limit = float(turned.abs().max())
    for axis, grid, title in [
        (axes[0], plain, "Without turning: the same word scores\nthe same at every place"),
        (axes[1], turned, "With RoPE: the score changes with place,\nbut every diagonal is one number"),
    ]:
        axis.imshow(grid.numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit)
        for row in range(places):
            for column in range(places):
                value = float(grid[row, column])
                axis.text(column, row, f"{value:.1f}", ha="center", va="center", fontsize=9,
                          color="white" if abs(value) > 0.6 * limit else "black")
        axis.set_xticks(range(places), range(places))
        axis.set_yticks(range(places), range(places))
        axis.set_xlabel("key place")
        axis.set_ylabel("query place")
        axis.set_title(title, fontsize=10)
    gaps = list(range(-places + 1, places))
    axes[2].plot(gaps, [float(turned.diagonal(gap)[0]) for gap in gaps], marker="o", color="#2a6f97",
                 label="score after RoPE")
    axes[2].axhline(float(plain[0, 0]), color="#b91c1c", linestyle="--", label="score without turning")
    axes[2].axvline(0, color="#9ca3af", linewidth=1)
    axes[2].set_xlabel("gap = key place - query place")
    axes[2].set_ylabel("score")
    axes[2].set_title("Score depends only on the gap;\ngap 0 gives back the unturned score", fontsize=10)
    axes[2].legend(fontsize=8)
    figure.suptitle(f"The same query and key, placed at six places. Turning keeps each vector's length "
                    f"({query.norm():.2f} and {key.norm():.2f})", fontsize=11)
    return save(figure, out, FIGURE_FILENAMES[1])


def main(out: Path = LESSON / "images") -> list[Path]:
    check_what_the_figures_claim()
    out.mkdir(parents=True, exist_ok=True)
    return [rope_turns_pairs(out), rope_dot_product_gap(out)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=LESSON / "images")
    for path in main(parser.parse_args().out):
        print("Saved", path)
