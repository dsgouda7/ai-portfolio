"""Draw Part 6's results; the modern-decoder computations stay in the notebook."""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from matplotlib.animation import FuncAnimation
from torch import Tensor

DARK, BLUE, AMBER, GREEN, RED = "#1a1a2e", "#60a5fa", "#f59e0b", "#22c55e", "#ef4444"


def configure_plots() -> None:
    """Use the dark figure style shared by every Part 6 picture."""
    plt.rcParams.update({"figure.dpi": 110, "figure.facecolor": DARK, "axes.facecolor": DARK})


def draw_norm_panels(
    tokens: Sequence[str], activations: Tensor, layer_normed: Tensor, rms_normed: Tensor,
    ln_mean: Tensor, rn_mean: Tensor, rn_rms: Tensor,
) -> None:
    """Heatmaps of raw, LayerNorm and RMSNorm rows, plus each token's mean and RMS."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), facecolor=DARK)
    for axis, data, title in zip(axes.flat[:3], [activations, layer_normed, rms_normed], ["Raw", "LayerNorm", "RMSNorm"]):
        image = axis.imshow(data.numpy(), aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
        axis.set_title(title, color="white")
        axis.set_yticks(range(len(tokens)), tokens, color="white")
        axis.tick_params(axis="x", colors="white")
        fig.colorbar(image, ax=axis, fraction=0.046)
    x = np.arange(len(tokens))
    axes[1, 1].plot(x, ln_mean.numpy(), marker="o", color=BLUE, label="LayerNorm mean")
    axes[1, 1].plot(x, rn_mean.numpy(), marker="o", color=AMBER, label="RMSNorm mean")
    axes[1, 1].plot(x, rn_rms.numpy(), marker="s", color=GREEN, label="RMSNorm RMS")
    axes[1, 1].set_xticks(x, tokens, rotation=25, ha="right", color="white")
    axes[1, 1].tick_params(axis="y", colors="white")
    axes[1, 1].legend(facecolor=DARK, labelcolor="white")
    axes[1, 1].set_title("Per-token contracts", color="white")
    fig.tight_layout(); plt.show()


def draw_normalization_animation(
    tokens: Sequence[str], activations: Tensor, layer_normed: Tensor, rms_normed: Tensor,
) -> None:
    """Animate one token vector, token by token, before and after each normalization."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), facecolor=DARK, sharey=True)
    series = [activations, layer_normed, rms_normed]
    lines = []
    for axis, title, color in zip(axes, ["Before", "LayerNorm", "RMSNorm"], [RED, BLUE, AMBER]):
        line, = axis.plot(range(12), np.zeros(12), color=color, marker="o")
        axis.axhline(0, color="white", linewidth=0.7)
        axis.set_ylim(-4, 4)
        axis.set_title(title, color="white")
        axis.tick_params(colors="white")
        lines.append(line)
    title_text = fig.suptitle("", color="white", fontsize=13)
    def update_normalization(frame):
        for line, values in zip(lines, series):
            line.set_ydata(values[frame].numpy())
        title_text.set_text(f"Token {frame + 1}: {tokens[frame]}")
        return [*lines, title_text]
    normalization_animation = FuncAnimation(fig, update_normalization, frames=len(tokens), interval=650, blit=False)
    normalization_html = normalization_animation.to_jshtml()
    plt.close(fig)
    print("What to watch: LayerNorm recenters each frame; RMSNorm rescales while retaining the token's offset.")
    display(HTML(normalization_html))


def draw_gradient_norms(gradient_norms: Mapping[str, float]) -> None:
    """Bar chart of the input gradient norm through the 24-block stack, per norm type."""
    fig, axis = plt.subplots(figsize=(6, 3.6), facecolor=DARK)
    axis.bar(gradient_norms.keys(), gradient_norms.values(), color=[BLUE, AMBER])
    axis.set_title("24-block seeded residual stack", color="white")
    axis.set_ylabel("Input gradient norm", color="white"); axis.tick_params(colors="white")
    plt.show()


def draw_gate_animation(
    tokens: Sequence[str], candidate_values: Tensor, gate_values: Tensor, gated_values: Tensor,
) -> None:
    """Animate candidate content, learned gate and gated output, token by token."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), facecolor=DARK, sharey=True)
    lines = []
    for axis, title, color in zip(axes, ["Candidate", "Learned gate", "Gated result"], [BLUE, AMBER, GREEN]):
        line, = axis.plot(range(10), np.zeros(10), marker="o", color=color)
        axis.axhline(0, color="white", linewidth=0.7); axis.set_ylim(-4, 4)
        axis.set_title(title, color="white"); axis.tick_params(colors="white")
        lines.append(line)
    title_text = fig.suptitle("", color="white", fontsize=13)
    def update_gate(frame):
        for line, values in zip(lines, [candidate_values, gate_values, gated_values]):
            line.set_ydata(values[frame].numpy())
        title_text.set_text(f"Token {frame + 1}: {tokens[frame]}")
        return [*lines, title_text]
    gate_animation = FuncAnimation(fig, update_gate, frames=len(tokens), interval=650, blit=False)
    gate_html = gate_animation.to_jshtml()
    plt.close(fig)
    print("What to watch: the candidate stays identifiable while the gate suppresses, preserves, or reverses features.")
    display(HTML(gate_html))


def draw_gqa_ownership(ownership: np.ndarray) -> None:
    """Matrix showing which key/value group each query head reads."""
    n_query_heads, n_kv_heads = ownership.shape
    fig, axis = plt.subplots(figsize=(7, 5), facecolor=DARK)
    axis.imshow(ownership, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(n_kv_heads), [f"KV {i}" for i in range(n_kv_heads)], color="white")
    axis.set_yticks(range(n_query_heads), [f"Q {i}" for i in range(n_query_heads)], color="white")
    axis.set_xlabel("Shared key/value group", color="white"); axis.set_ylabel("Query head", color="white")
    axis.set_title(f"GQA ownership: {n_query_heads} queries, {n_kv_heads} KV groups", color="white")
    for row in range(n_query_heads):
        for column in range(n_kv_heads):
            axis.text(column, row, str(ownership[row, column]), ha="center", va="center", color="white")
    plt.show()


def draw_sharing_animation(n_query_heads: int, n_kv_heads: int) -> None:
    """Animate each query head connecting to the shared key/value group it reads."""
    queries_per_group = n_query_heads // n_kv_heads
    fig, axis = plt.subplots(figsize=(10, 5), facecolor=DARK)
    query_x = np.linspace(0.08, 0.92, n_query_heads)
    kv_x = np.linspace(0.16, 0.84, n_kv_heads)
    axis.scatter(query_x, np.full(n_query_heads, 0.78), s=650, color=BLUE, edgecolor="white")
    axis.scatter(kv_x, np.full(n_kv_heads, 0.22), s=850, color=AMBER, edgecolor="white")
    for index, x_pos in enumerate(query_x): axis.text(x_pos, 0.78, f"Q{index}", ha="center", va="center", color="white")
    for index, x_pos in enumerate(kv_x): axis.text(x_pos, 0.22, f"KV{index}", ha="center", va="center", color="white")
    connections = []
    for query_head, x_pos in enumerate(query_x):
        group = query_head // queries_per_group
        line, = axis.plot([x_pos, kv_x[group]], [0.70, 0.30], color="#475569", linewidth=1.5)
        connections.append(line)
    status = axis.text(0.5, 0.95, "", ha="center", color="white", fontsize=13)
    axis.set_xlim(0, 1); axis.set_ylim(0.05, 1.0); axis.axis("off")
    def update_sharing(frame):
        for index, line in enumerate(connections):
            line.set_color(GREEN if index == frame else "#475569")
            line.set_linewidth(4 if index == frame else 1.5)
        status.set_text(f"Q{frame} reads KV group {frame // queries_per_group}")
        return [*connections, status]
    sharing_animation = FuncAnimation(fig, update_sharing, frames=n_query_heads, interval=500, blit=False)
    sharing_html = sharing_animation.to_jshtml()
    plt.close(fig)
    print("What to watch: query identity stays separate while pairs converge on the same stored key/value group.")
    display(HTML(sharing_html))


def draw_kv_costs(kv_measurements: Mapping[str, tuple[int, int]]) -> None:
    """Bars of K/V projection parameters and cache elements per token for MHA, GQA and MQA."""
    labels = list(kv_measurements)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=DARK)
    axes[0].bar(labels, [kv_measurements[x][0] for x in labels], color=[BLUE, AMBER, GREEN])
    axes[1].bar(labels, [kv_measurements[x][1] for x in labels], color=[BLUE, AMBER, GREEN])
    for axis, title, ylabel in zip(axes, ["Measured K/V projection parameters", "Measured cache elements per token"], ["Parameters", "Elements"]):
        axis.set_title(title, color="white"); axis.set_ylabel(ylabel, color="white")
        axis.tick_params(axis="x", rotation=20, colors="white"); axis.tick_params(axis="y", colors="white")
    fig.tight_layout(); plt.show()


def draw_tensor_flow(flow: Sequence[tuple[str, tuple[int, ...]]]) -> None:
    """Boxes and arrows for the tensor shape after each stage of the forward pass."""
    fig, axis = plt.subplots(figsize=(14, 3.2), facecolor=DARK)
    for index, (label, shape) in enumerate(flow):
        color = GREEN if label == "Logits" else BLUE if index else AMBER
        axis.text(index, 0.5, f"{label}\n{shape}", ha="center", va="center", color="white", bbox={"boxstyle": "round,pad=0.5", "facecolor": color, "edgecolor": "white"})
        if index < len(flow) - 1:
            axis.annotate("", xy=(index + 0.72, 0.5), xytext=(index + 0.28, 0.5), arrowprops={"arrowstyle": "->", "color": "white", "lw": 2})
    axis.set_xlim(-0.6, len(flow) - 0.4); axis.set_ylim(0, 1); axis.axis("off")
    axis.set_title("TinyModernLM tensor flow from the executed pass", color="white")
    plt.show()


def draw_parameter_accounting(component_counts: Mapping[str, int]) -> None:
    """One stacked bar splitting the model's unique parameters by component."""
    fig, axis = plt.subplots(figsize=(10, 2.8), facecolor=DARK)
    left = 0
    for (label, count), color in zip(component_counts.items(), [BLUE, AMBER, GREEN, RED]):
        axis.barh([0], [count], left=left, label=f"{label}: {count:,}", color=color)
        left += count
    axis.set_xlabel("Unique trainable parameters", color="white"); axis.set_yticks([]); axis.tick_params(colors="white")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, facecolor=DARK, labelcolor="white")
    axis.set_title("TinyModernLM component accounting", color="white")
    plt.show()
