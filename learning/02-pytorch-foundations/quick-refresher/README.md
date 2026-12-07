# PyTorch Training Skeleton: Quick Refresher

Already know PyTorch? Refresh the core classifier loop, then use the notebook's table to find gaps.
It does not run validation, device placement, scheduling, mixed precision, or checkpoint recovery,
so it is not evidence of full lifecycle readiness.

**For missing pieces:** [full Stage 02 route](../README.md).
**Once those pieces are familiar:** [Sequence Memory](../../03-language-model-foundations/01-sequence-memory/README.md).

## Setup

Run from this directory: [Windows](setup.ps1) (`.\setup.ps1`) or
[Linux/macOS](setup.sh) (`bash ./setup.sh`). Packages: [requirements.txt](requirements.txt).

## Lesson

### The whole loop in working memory

Wire batches, prediction, loss, updates, and inference; follow its table for the
validation and saved-state topics it does not run.
[Notebook](pytorch-training-skeleton.ipynb)

Keep parameters, activations, gradients, and Adam's memory separate, told
without code.
[Theory notes](notes/pytorch-training-skeleton-theory.md)
