# Optional Framework Translation

Already know Keras? Translate its layers, weight layouts, gradients, and training loop using
penguin measurements and species labels. This is optional, not the next required chapter.

**Return to:** [Stage 02](../../README.md).

## Setup

Run from this directory: [Windows](setup.ps1) (`.\setup.ps1`) or
[Linux/macOS](setup.sh) (`bash ./setup.sh`). Packages: [requirements.txt](requirements.txt).

## Lesson

### Who is doing the work behind `fit()`?

Translate layers, weight layouts, gradients, and training on penguin
measurements. Keras snippets are reference-only; the runnable cells use PyTorch
and bundled data. Rows reused to choose settings are validation, not an
untouched final test.
[Antarctic Field Guide notebook](01-keras-to-pytorch-antarctic-field-guide.ipynb)

Follow fixed-weight arithmetic, gradient lifetimes, and the 45-update clearing
comparison, told without code.
[Theory notes](notes/01-keras-to-pytorch-antarctic-field-guide-theory.md)

## Folders

Illustrations and the autograd-graph animation shown in the notebook.
[images/](images/)
