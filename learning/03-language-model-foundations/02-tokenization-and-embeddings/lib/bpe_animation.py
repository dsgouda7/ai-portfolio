"""Draw the 02A BPE toy example as a round-by-round animation.

Every frame is recorded from a real tokenizer run, so the picture can't drift from the code.
"""

from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

COUNT_COLOUR, GLUE_COLOUR, PLAIN_COLOUR = "#f59e0b", "#34d399", "#334155"


def record_rounds(tokenizer_class, text, max_vocab_size):
    # Train once, then replay each learned glue step to capture what the words looked like.
    tokenizer = tokenizer_class(max_vocab_size=max_vocab_size)
    tokenizer.tokenize(text)
    pieces = [list(word) + ["</w>"] for word in text.split()]
    frames = [("Start: every word is letters + </w>", [list(p) for p in pieces], None, None)]
    for round_number, (pair, times) in enumerate(tokenizer.merges, start=1):
        counts = Counter((p[i], p[i + 1]) for p in pieces for i in range(len(p) - 1))
        tie = " (tie: first counted wins)" if list(counts.values()).count(times) > 1 else ""
        frames.append((f"Round {round_number} - count: {pair[0]} + {pair[1]} appears {times}x{tie}",
                       [list(p) for p in pieces], pair, None))
        for p in pieces:
            tokenizer.merge_pair(p, pair)
        glued = "".join(pair)
        frames.append((f"Round {round_number} - glue: {glued} gets ID {tokenizer.vocab[glued]}",
                       [list(p) for p in pieces], None, glued))
    return tokenizer, frames


def animate_bpe(tokenizer_class, text="cat sat mat", max_vocab_size=11):
    tokenizer, frames = record_rounds(tokenizer_class, text, max_vocab_size)
    vocab_order = list(tokenizer.vocab)
    starting_size = len(vocab_order) - len(tokenizer.merges)
    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#1a1a2e")

    def draw(frame):
        title, words, pair, glued = frames[frame]
        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.axis("off")
        ax.set_title(title, color="white", fontsize=12)
        for row, word in enumerate(words):
            x, y = 0.3, 3 - row
            for i, piece in enumerate(word):
                in_pair = pair is not None and any(
                    (word[k], word[k + 1]) == pair and i in (k, k + 1) for k in range(len(word) - 1))
                colour = COUNT_COLOUR if in_pair else GLUE_COLOUR if piece == glued else PLAIN_COLOUR
                width = 0.35 + 0.22 * len(piece)
                ax.add_patch(plt.Rectangle((x, y - 0.3), width, 0.6, color=colour))
                ax.text(x + width / 2, y, piece, ha="center", va="center", color="white", fontsize=11)
                x += width + 0.1
        known = starting_size + sum(1 for _, _, _, g in frames[:frame + 1] if g)
        ax.text(7.2, 3.6, "vocabulary", color="white", fontsize=11)
        for k, piece in enumerate(vocab_order[:known]):
            ax.text(7.2, 3.2 - 0.27 * k, f"{tokenizer.vocab[piece]:>2}  {piece}",
                    color="#e2e8f0", fontsize=9, family="monospace")

    animation = FuncAnimation(fig, draw, frames=len(frames), interval=1400)
    plt.close(fig)
    return HTML(animation.to_jshtml())
