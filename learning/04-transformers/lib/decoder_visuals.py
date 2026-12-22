"""Figures for Part 4 (the decoder-only language model); the notebook computes, these functions draw."""

import matplotlib.pyplot as plt


def draw_loss_curves(honest_history, cheating_history, floor):
    """Plot the per-epoch loss with the causal rule on and off against the honest floor."""
    epochs = range(1, len(honest_history) + 1)
    with plt.rc_context({"figure.dpi": 110, "figure.facecolor": "white"}):
        fig, axis = plt.subplots(figsize=(8, 3.8))
        axis.plot(epochs, honest_history, color="#2a6f97", label="causal rule ON")
        axis.plot(epochs, cheating_history, color="#c44e52", label="causal rule OFF")
        axis.axhline(floor, color="black", linestyle="--", label=f"floor for an honest guesser ({floor:.2f})")
        axis.set_yscale("log")
        axis.set_xlabel("epoch"); axis.set_ylabel("loss (log scale)")
        axis.set_title("A loss below the floor is not learning")
        axis.legend()
        plt.tight_layout(); plt.show()
