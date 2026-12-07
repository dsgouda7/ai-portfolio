# Part 05: The Modern Training Lifecycle

Keep the fuel task, but separate training from validation, choose the best epoch, and return
predictions to fuel units. Mixed precision runs only on CUDA; Lightning and compile are explained, not run.

The best-model file reloads for inference. The separate training-state snapshot gets a key check,
not a same-next-update recovery test.

**Before this:** [Data, Checkpoints, and Hyperparameters](../04-data-checkpoints-and-hyperparameters/README.md).
**Next:** [Sequence Memory](../../03-language-model-foundations/01-sequence-memory/README.md) adds ordered history; no fuel artifact is needed.

## Setup

Run from this directory: [Windows](setup.ps1) (`.\setup.ps1`) or
[Linux/macOS](setup.sh) (`bash ./setup.sh`). Packages: [requirements.txt](requirements.txt).

## Lesson

### Learning room, exam room, and the model worth keeping

Reload the best model for fuel predictions, and check the training snapshot's
keys rather than claiming interruption recovery.
[Notebook](05-modern-training-lifecycle.ipynb)

Why validation mode, preprocessing, and best-model selection matter, told
without code.
[Theory notes](notes/05-modern-training-lifecycle-theory.md)

## Folders

The best model kept for inference and the separate training-state snapshot, both
written by the notebook.
[artifacts/](artifacts/)
