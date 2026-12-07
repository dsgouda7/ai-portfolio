# Stage 02: PyTorch Foundations

Learn the PyTorch loop, named tensor axes, batches, validation, and saving state.
Every part follows the same complaint chain: a small sensor-style task shows what
breaks, then the next tool fixes exactly that problem.

**Previous:** [ML Foundations](../01-ml-foundations/README.md)
**Next:** [Sequence Memory](../03-language-model-foundations/01-sequence-memory/README.md) — reuse the loop, but add a way to remember earlier inputs.

## Setup

Each part has its own setup script and requirements. Run setup from that part's
directory, then pick the notebook kernel it registers.

## Required route, in order

### 01 — The deep-learning map

Train a curved sensor response, keeping prediction, error measurement, error
tracing, and weight updates as separate jobs in one tiny learning run.
[Part 01](01-deep-learning-map/README.md)

### 02 — Tensors and autograd

Add text-shaped axes so shape mistakes become visible, then let PyTorch work out
how each value affects an error.
[Part 02](02-tensors-and-autograd/README.md)

### 03 — Models and training loops

Return to two sensor columns and one fuel target, and move from loose arrays to a
model that owns its weights and a loop with explicit update steps.
[Part 03](03-models-and-training-loops/README.md)

### 04 — Data, checkpoints, and hyperparameters

Check that batching delivers every row, reload weights to get the same
predictions, save a training-state snapshot, and compare learning rates.
[Part 04](04-data-checkpoints-and-hyperparameters/README.md)

### 05 — The modern training lifecycle

Keep validation separate from learning, select and reload the best model, and
check the saved snapshot's fields.
[Part 05](05-modern-training-lifecycle/README.md)

The snapshots in Parts 04–05 save selected training state; they do not prove the same next update
after an interruption. Text-shaped tensors check mechanics, not language learning.

## Shortcut

Already know PyTorch? The quick refresher checks the core loop, not validation or
checkpoint recovery. Its table points back to the parts that fill any gaps.
[Training Skeleton Quick Refresher](quick-refresher/README.md)

## Optional branches

Neither branch is required before language models. Translate familiar Keras code
into an explicit PyTorch loop, or inspect reusable filters and image
reconstruction.
[Optional branches](optional/README.md) · [Framework translation](optional/framework-translation/README.md) · [Vision](optional/vision/README.md)

## Folders

Illustrations shared by several parts and branches, plus the prompt manifest used
to generate them.
[images/](images/)

## Code layout

One-off authoring and validation scripts that rewrote and checked this stage's
notebooks and notes. They read backups from a past session folder, so they are
kept for the record rather than for routine use.
[scripts/](scripts/)
