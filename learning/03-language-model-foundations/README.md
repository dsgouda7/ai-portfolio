# Stage 03: Language-Model Foundations

You know the PyTorch training loop. Now ask what a model needs to remember, how text becomes
numbers, and why a writer might need to look back at its input.

**Before this:** [Stage 02 — PyTorch Foundations](../02-pytorch-foundations/README.md).
**After this:** [Stage 04 — Transformers](../04-transformers/README.md) replaces recurrent reading
with attention and position information.

## Setup

Each chapter has its own setup script and notebook kernel; its README tells you what to run.

## Main chapters, in order

| Chapter | Start with | What changes |
|---|---|---|
| [01. Sequence memory](01-sequence-memory/README.md) | [01A notebook](01-sequence-memory/01A-sequence-memory-theory.ipynb) · [theory notes](01-sequence-memory/notes/01A-sequence-memory-theory.md) | Carry a clue through time; test RNN and LSTM memory |
| [02. Tokenization and embeddings](02-tokenization-and-embeddings/README.md) | [02A notebook](02-tokenization-and-embeddings/02A-tokenization-and-embeddings-theory.ipynb) · [theory notes](02-tokenization-and-embeddings/notes/02A-tokenization-and-embeddings-theory.md) | Turn pet-sitter's notes into pieces, IDs, learned rows, and padded batches |
| [03. Language models](03-language-models/README.md) | [03A notebook](03-language-models/03A-training-skeleton-and-word-objectives.ipynb) · [theory notes](03-language-models/notes/03A-training-skeleton-and-word-objectives-theory.md) | Make practice questions from text, then follow fixed windows, recurrent memory, and source attention |

### 01 — Sequence memory

Follow an early clue through theory, a text lab, and an audible comparison.
Chapter 01B uses token IDs and masks to test memory before Chapter 02 explains how they work.
That preview is intentional: you don't need to master tokenization before studying recurrence.
[Chapter guide](01-sequence-memory/README.md)

### 02 — Tokenization and embeddings

Turn text into reusable pieces, integer addresses, and learned rows, then check why
blank batch slots must not count as evidence.
[Chapter guide](02-tokenization-and-embeddings/README.md)

### 03 — Language models

Word objectives, then ordered windows, then RNN/LSTM memory, then a writer that looks
back at its input. Includes theory notes and code-only versions of each notebook.
The model-evolution lessons form the consolidated 03B–03C route; follow the links there.
[Chapter guide](03-language-models/README.md)

![Piano notes become token pieces, integer addresses, and learned rows, then shifted next-note targets, padding, and separate input and loss masks. All are first used in the Chapter 01B lab and formally explained in Chapter 02.](images/03-first-use-concept-map.png)

## Optional

The larger three-model experiment behind 03A, kept separate from the compact
embedding-learning path.
[Word-objective comparison lab](03-language-models/optional/03A-word-objective-comparison-lab.ipynb)

Compare counts with learned static vectors without delaying the main route.
Background, not a prerequisite.
[Embedding history](optional/README.md)

## Folders

The stage concept map shown above, plus the prompts used to make it.
[images/](images/)

Optional background branches.
[optional/](optional/README.md)
