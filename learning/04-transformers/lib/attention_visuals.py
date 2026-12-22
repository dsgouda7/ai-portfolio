"""Draw Part 1's results; attention and position calculations stay in the notebook."""

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from IPython.display import HTML, display
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from torch import Tensor


def configure_plots() -> None:
    """Set the shared figure resolution and background for the lesson's plots."""
    plt.rcParams.update({"figure.dpi": 110, "figure.facecolor": "white"})


def _array(tensor: Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _draw_query(axis: Axes, tokens: Sequence[str], query_index: int) -> None:
    axis.scatter(range(len(tokens)), np.zeros(len(tokens)), s=420,
                 color="#d1d5db", edgecolor="#6b7280")
    for index, token in enumerate(tokens):
        axis.text(index, 0, token, ha="center", va="center")
    axis.scatter(query_index, 0, s=560, color="#fbbf24", edgecolor="#92400e")
    axis.axis("off")


def show_minimal_attention(
    tokens: Sequence[str], query_index: int, scores: Tensor,
    weights: Tensor, context_vector: Tensor,
) -> None:
    """Draw the four attention steps as a storyboard, then as an animation."""
    score_values, weight_values, context_values = map(_array, (scores, weights, context_vector))
    features = [f"d{i}" for i in range(len(context_values))]
    query_token = tokens[query_index]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.7))
    _draw_query(axes[0], tokens, query_index)
    axes[0].set_title(f"1. Pick the query: {query_token}")
    axes[1].bar(tokens, score_values, color="#2a6f97")
    axes[1].set_title("2. Compare with every key")
    axes[1].set_ylabel("scaled score")
    axes[2].bar(tokens, weight_values, color="#d97706")
    axes[2].set_title("3. Softmax: weights sum to one")
    axes[2].set_ylabel("routing weight")
    axes[3].bar(features, context_values, color="#15803d")
    axes[3].set_title("4. Blend the value vectors")
    axes[3].set_ylabel("context feature")
    for axis in axes[1:3]:
        axis.tick_params(axis="x", rotation=25)
    plt.suptitle("Minimal attention: ask, compare, normalize, retrieve")
    plt.tight_layout()
    plt.show()

    fig, axis = plt.subplots(figsize=(8, 3.8))

    def reveal_attention(stage: int) -> None:
        axis.clear()
        if stage == 0:
            _draw_query(axis, tokens, query_index)
            axis.set_ylim(-0.5, 0.5)
            axis.set_title(f"1. {query_token} asks a question")
        elif stage == 1:
            axis.bar(tokens, score_values, color="#2a6f97")
            axis.set_title(f"2. compare {query_token} with every key")
        elif stage == 2:
            axis.bar(tokens, weight_values, color="#d97706")
            axis.set_ylim(0, 1)
            axis.set_title("3. softmax creates routing weights")
        else:
            axis.bar(features, context_values, color="#15803d")
            axis.set_title("4. weighted values become context")

    animation = FuncAnimation(fig, reveal_attention, frames=4, interval=1100, repeat=True)
    plt.close(fig)
    display(HTML(animation.to_jshtml(default_mode="loop")))


def plot_permutation_attention(
    tokens: Sequence[str], original_weights: Tensor,
    shuffled_weights: Tensor, permutation: Sequence[int],
) -> None:
    """Draw the attention weights for the original and the shuffled word order."""
    shuffled_tokens = [tokens[int(index)] for index in permutation]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.heatmap(_array(original_weights), ax=axes[0], cmap="Blues", vmin=0, vmax=1,
                xticklabels=tokens, yticklabels=tokens)
    sns.heatmap(_array(shuffled_weights), ax=axes[1], cmap="Blues", vmin=0, vmax=1,
                xticklabels=shuffled_tokens, yticklabels=shuffled_tokens)
    axes[0].set_title("Original row order")
    axes[1].set_title("Shuffled row order")
    for axis in axes:
        axis.set_xlabel("Key")
        axis.set_ylabel("Query")
    plt.tight_layout()
    plt.show()


def plot_additive_position(
    tokens: Sequence[str], position_table: Tensor, positioned_vectors: Tensor,
) -> None:
    """Draw the position pattern and each word's row after adding it."""
    length, width = position_table.shape
    features = [f"d{i}" for i in range(width)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    sns.heatmap(_array(position_table), ax=axes[0], cmap="RdBu_r", center=0,
                xticklabels=features, yticklabels=range(length))
    sns.heatmap(_array(positioned_vectors), ax=axes[1], cmap="RdBu_r", center=0,
                xticklabels=features, yticklabels=tokens)
    axes[0].set_title("Position pattern")
    axes[1].set_title("Token + position")
    axes[0].set_ylabel("Position")
    axes[1].set_ylabel("Token position")
    plt.tight_layout()
    plt.show()


def plot_counter_versus_waves(wave_table: Tensor, num_positions: int = 60) -> None:
    """Left: a position counter grows without limit. Right: one fast and one slow wave pair stay in [-1, 1]."""
    wave = _array(wave_table)[:num_positions]
    places = np.arange(len(wave))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(places, places, color="#dc2626", lw=2, label="counter: 0, 1, 2, 3, ...")
    axes[0].axhspan(-1, 1, color="#2563eb", alpha=0.25, label="where a word's numbers live (about -1 to 1)")
    axes[0].set(title="Counter: the position drowns the word", xlabel="Position", ylabel="Number added")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].plot(places, wave[:, 0], color="#d97706", lw=1.8, label="fast pair (first number)")
    axes[1].plot(places, wave[:, 2], color="#2563eb", lw=1.8, label="slow pair (first number)")
    axes[1].axhspan(-1, 1, color="#2563eb", alpha=0.08)
    axes[1].set(title="Waves: always between -1 and 1", xlabel="Position", ylim=(-1.6, 1.6))
    axes[1].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_position_similarity(pure_similarity: Tensor, projected_similarity: Tensor) -> None:
    """Draw position-to-position similarity before and after mixing and projection."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for axis, matrix, title in [
        (axes[0], pure_similarity, "Pure position pattern\nclean distance bands"),
        (axes[1], projected_similarity,
         "After content + random Q projection\nrelative pattern is harder to read"),
    ]:
        sns.heatmap(_array(matrix), ax=axis, cmap="RdBu_r", vmin=-1, vmax=1, square=True)
        axis.set_xlabel("Position")
        axis.set_ylabel("Position")
        axis.set_title(title)
    plt.tight_layout()
    plt.show()


def _draw_rope_dial(axis: Axes, angle: float) -> None:
    axis.add_patch(plt.Circle((0, 0), 1, fill=False, color="#9ca3af"))
    axis.arrow(0, 0, math.cos(angle), math.sin(angle), width=0.035,
               head_width=0.16, length_includes_head=True, color="#d97706")
    axis.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
    axis.axhline(0, color="#d1d5db", lw=0.7)
    axis.axvline(0, color="#d1d5db", lw=0.7)
    axis.set_xticks([])
    axis.set_yticks([])


def plot_rope_dial(angle: float, position: int) -> None:
    """Draw one RoPE dial (a single pair) turned to `angle` at `position`."""
    fig, axis = plt.subplots(figsize=(3.3, 3.3), subplot_kw={"aspect": "equal"})
    _draw_rope_dial(axis, angle)
    axis.set_title(f"Attempt 1: pair 0 at position {position}")
    plt.tight_layout()
    plt.show()


def plot_rope_storyboard(
    positions: Sequence[int], speeds: Sequence[float], angles: Sequence[Sequence[float]],
) -> None:
    """Draw every RoPE dial at several positions as a grid of snapshots."""
    angles = np.asarray(angles, dtype=float)
    fig, axes = plt.subplots(len(speeds), len(positions), figsize=(11, 7),
                             subplot_kw={"aspect": "equal"}, squeeze=False)
    for pair_index, row_axes in enumerate(axes):
        for column, position in enumerate(positions):
            axis = row_axes[column]
            _draw_rope_dial(axis, float(angles[column, pair_index]))
            if pair_index == 0:
                axis.set_title(f"position {position}")
            if column == 0:
                axis.set_ylabel(f"pair {pair_index}\nspeed {speeds[pair_index]:.2f}")
    fig.suptitle("Attempt 2: every pair, across several token positions")
    plt.tight_layout()
    plt.show()


def animate_rope_dials(
    positions: Sequence[int], speeds: Sequence[float], angles: Sequence[Sequence[float]],
) -> None:
    """Animate every RoPE dial turning as the token position grows."""
    angles = np.asarray(angles, dtype=float)
    fig, axes = plt.subplots(1, len(speeds), figsize=(10, 3.2),
                             subplot_kw={"aspect": "equal"}, squeeze=False)

    def draw_rope_frame(frame: int) -> None:
        for pair_index, axis in enumerate(axes[0]):
            axis.clear()
            _draw_rope_dial(axis, float(angles[frame, pair_index]))
            axis.set_title(f"pair {pair_index}: speed={speeds[pair_index]:.2f}")
        fig.suptitle(f"Attempt 3: RoPE dials at token position {positions[frame]}")

    animation = FuncAnimation(fig, draw_rope_frame, frames=len(positions),
                               interval=140, repeat=True)
    plt.close(fig)
    display(HTML(animation.to_jshtml(default_mode="loop")))


def _draw_key_pair(axis: Axes, original: np.ndarray, turned: np.ndarray) -> None:
    # Each panel is zoomed to its own pair so a short pair stays visible.
    length = float(np.hypot(*original))
    limit = 1.35 * length
    axis.add_patch(plt.Circle((0, 0), length, fill=False, color="#9ca3af", linestyle="--"))
    for (x, y), color in [(original, "#d1d5db"), (turned, "#d97706")]:
        axis.arrow(0, 0, float(x), float(y), width=0.03 * length, head_width=0.13 * length,
                   length_includes_head=True, color=color)
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit))
    axis.axhline(0, color="#e5e7eb", lw=0.7)
    axis.axvline(0, color="#e5e7eb", lw=0.7)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel(f"({turned[0]:+.2f}, {turned[1]:+.2f})")


def _pairs(vector) -> np.ndarray:
    if isinstance(vector, Tensor):
        vector = vector.detach().cpu()
    return np.asarray(vector, dtype=float).reshape(-1, 2)


def plot_turned_key_storyboard(
    word: str, positions: Sequence[int], original_vector,
    turned_by_position: Sequence, speeds: Sequence[float],
) -> None:
    """Draw a word's key pair by pair at several positions, unturned versus turned."""
    original_pairs = _pairs(original_vector)
    rows, columns = len(original_pairs), len(positions)
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.2 * rows + 0.6),
                             subplot_kw={"aspect": "equal"}, squeeze=False)
    for pair_index, row_axes in enumerate(axes):
        for column, position in enumerate(positions):
            axis = row_axes[column]
            turned_pairs = _pairs(turned_by_position[position])
            _draw_key_pair(axis, original_pairs[pair_index], turned_pairs[pair_index])
            if pair_index == 0:
                axis.set_title(f"{word} at position {position}")
            if column == 0:
                axis.set_ylabel(f"pair {pair_index}\nspeed {speeds[pair_index]:.2f}")
    fig.suptitle(f"{word}'s key: the same two pairs, turned by position "
                 "(grey = unturned, orange = turned)")
    plt.tight_layout()
    plt.show()


def animate_turned_key(
    word: str, original_vector, turned_by_position: Sequence, speeds: Sequence[float],
) -> None:
    """Animate a word's key turning at every position."""
    original_pairs = _pairs(original_vector)
    fig, axes = plt.subplots(1, len(original_pairs), figsize=(4.4 * len(original_pairs), 4.6),
                             subplot_kw={"aspect": "equal"}, squeeze=False)

    def draw_key_frame(position: int) -> None:
        turned_pairs = _pairs(turned_by_position[position])
        for pair_index, axis in enumerate(axes[0]):
            axis.clear()
            turned = turned_pairs[pair_index]
            _draw_key_pair(axis, original_pairs[pair_index], turned)
            axis.set_title(f"pair {pair_index}: speed {speeds[pair_index]:.2f}, "
                           f"length {float(np.hypot(*turned)):.3f}")
        numbers = ", ".join(f"{value:+.2f}" for value in turned_pairs.reshape(-1))
        fig.suptitle(f"{word}'s key at position {position}: [{numbers}]")

    animation = FuncAnimation(fig, draw_key_frame, frames=len(turned_by_position),
                               interval=450, repeat=True)
    plt.close(fig)
    display(HTML(animation.to_jshtml(default_mode="loop")))


def plot_qkv_projections(
    tokens: Sequence[str], x: Tensor, queries: Tensor, keys: Tensor, values: Tensor,
) -> None:
    """Draw the input rows and the Q, K and V spaces they are converted into."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.7))
    for axis, matrix, title, color in [
        (axes[0], x, "Input geometry", "#6b7280"),
        (axes[1], queries, "Q: what each token seeks", "#2563eb"),
        (axes[2], keys, "K: what each token advertises", "#d97706"),
        (axes[3], values, "V: what each token sends", "#15803d"),
    ]:
        points = _array(matrix)[:, :2]
        axis.scatter(points[:, 0], points[:, 1], s=70, color=color)
        for token_index, token in enumerate(tokens):
            axis.text(points[token_index, 0], points[token_index, 1], f" {token}", fontsize=8)
        axis.axhline(0, color="#d1d5db", lw=0.7)
        axis.axvline(0, color="#d1d5db", lw=0.7)
        axis.set_title(title)
        axis.set_xlabel("feature 0")
        axis.set_ylabel("feature 1")
    plt.suptitle("The same token cloud is stretched and rotated into three job-specific spaces")
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for axis, matrix, title in zip(axes, [queries, keys, values], ["Queries", "Keys", "Values"]):
        sns.heatmap(_array(matrix), ax=axis, cmap="RdBu_r", center=0, cbar=False,
                    xticklabels=[f"d{i}" for i in range(matrix.shape[1])], yticklabels=tokens)
        axis.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_rope_attention(tokens: Sequence[str], raw_weights: Tensor, rope_weights: Tensor) -> None:
    """Draw attention weights without RoPE next to the weights with RoPE."""
    raw_values, rope_values = _array(raw_weights), _array(rope_weights)
    maximum = max(raw_values.max(), rope_values.max()).item()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, matrix, title in zip(
        axes, [raw_values, rope_values],
        ["Same projections, no RoPE", "Same projections, RoPE on Q and K"],
    ):
        sns.heatmap(matrix, ax=axis, cmap="mako", vmin=0, vmax=maximum,
                    xticklabels=tokens, yticklabels=tokens)
        axis.set_title(title)
        axis.set_xlabel("Key")
        axis.set_ylabel("Query")
    plt.tight_layout()
    plt.show()
