"""Plotting helpers for the 02B notebook. They draw results; the ideas live in the notebook."""

import matplotlib.pyplot as plt
import torch
from torch import nn


def plot_word_directions(before, after, word_to_id, words, colours=("#60a5fa", "#60a5fa", "#f59e0b")):
    # Keep only each row's direction, then project before and after onto one shared 2-D view
    # (so the two panels are comparable). Four numbers squashed to two can distort a little.
    rows = [word_to_id[word] for word in words]
    directions = nn.functional.normalize(torch.cat([before[rows], after[rows]]), dim=1)
    centred = directions - directions.mean(dim=0)
    _, _, main_axes = torch.linalg.svd(centred, full_matrices=False)
    points = (centred @ main_axes[:2].T).tolist()   # the "before" points, then the "after" points

    fig, panels = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for panel, start, title in zip(panels, [0, len(words)], ["Before training", "After training"]):
        for offset, (word, colour) in enumerate(zip(words, colours)):
            x, y = points[start + offset]
            panel.scatter(x, y, s=160, color=colour)
            panel.annotate(word, (x, y), xytext=(8, 6), textcoords="offset points", color="white", fontsize=12)
        panel.set_title(title, color="white")
        panel.tick_params(colors="#9ca3af")
    plt.tight_layout()
    plt.show()
