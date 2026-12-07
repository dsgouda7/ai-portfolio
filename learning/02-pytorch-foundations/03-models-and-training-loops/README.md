# Part 03: Models and Training Loops

Return to two sensor columns and one fuel target so raw tensor math and `nn.Module` can be
compared without a text objective. Run this before Part 04; it creates the required `artifacts/` files.

**Before this:** [Tensors and Autograd](../02-tensors-and-autograd/README.md).
**Next:** [Data, Checkpoints, and Hyperparameters](../04-data-checkpoints-and-hyperparameters/README.md).

## Setup

Run from this directory: [Windows](setup.ps1) (`.\setup.ps1`) or
[Linux/macOS](setup.sh) (`bash ./setup.sh`). Packages: [requirements.txt](requirements.txt).

## Lesson

### Who owns the weights?

Compare raw tensors and a module on two sensor columns and one fuel target, then
train with a loop whose update steps are written out.
[Notebook](03-models-and-training-loops.ipynb)

Why parameters need an owner and why the loss stays outside the model, told
without code.
[Theory notes](notes/03-models-and-training-loops-theory.md)

## Folders

The saved fuel model weights and its rebuilding configuration, written by the
notebook and read by Part 04.
[artifacts/](artifacts/)
