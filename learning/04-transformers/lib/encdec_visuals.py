"""Figures for Part 5 (the encoder-decoder); the notebook computes, these functions draw."""

import matplotlib.pyplot as plt

PLOT_STYLE = {"figure.dpi": 110, "figure.facecolor": "white"}


def draw_row_vs_note_bars(rows_results, one_note_results):
    """Bar chart of the same four measurements for the row-per-word writer and the one-note writer."""
    names = list(rows_results)
    positions = range(len(names))
    with plt.rc_context(PLOT_STYLE):
        fig, axis = plt.subplots(figsize=(9, 4))
        axis.bar([p - 0.2 for p in positions], [rows_results[n] for n in names], width=0.4, color="#2a6f97", label="a row per source word")
        axis.bar([p + 0.2 for p in positions], [one_note_results[n] for n in names], width=0.4, color="#c44e52", label="one averaged note")
        axis.set_xticks(list(positions), [n.replace(", ", ",\n").replace(" (", "\n(") for n in names], fontsize=8)
        axis.set_ylim(0, 1.2); axis.set_ylabel("share right")
        axis.set_title("Same training, different memory")
        axis.legend(loc="upper center", ncol=2)
        plt.tight_layout(); plt.show()


def draw_cross_attention_table(weights, source_words, steps):
    """Heatmap of cross-attention weights: one row per writing step, one column per source word."""
    source_labels = [f"{word}\n(word {i + 1})" for i, word in enumerate(source_words)]
    with plt.rc_context(PLOT_STYLE):
        fig, axis = plt.subplots(figsize=(6.5, 4.6))
        image = axis.imshow(weights.numpy(), cmap="Blues", vmin=0, vmax=1)
        axis.set_xticks(range(len(source_words)), source_labels, fontsize=8)
        axis.set_yticks(range(len(steps)), [f"step {i + 1}: {word}" for i, word in enumerate(steps)], fontsize=8)
        axis.set_xlabel("source word"); axis.set_ylabel("writing step")
        axis.set_title("Where each step looks (last writer layer)")
        fig.colorbar(image, ax=axis, label="attention weight")
        plt.tight_layout(); plt.show()
