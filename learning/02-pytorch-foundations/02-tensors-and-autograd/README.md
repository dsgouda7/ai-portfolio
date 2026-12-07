# Part 02: Tensors and Autograd

Name axes, expose shape mistakes, and check autograd. Text-shaped tensors add a position axis
to the sensor-row picture; the toy loss checks wiring, not language learning.

**Before this:** [The Deep-Learning Map](../01-deep-learning-map/README.md).
**Next:** [Models and Training Loops](../03-models-and-training-loops/README.md) gives trainable tensors a reusable home.

## Setup

Run from this directory: [Windows](setup.ps1) (`.\setup.ps1`) or
[Linux/macOS](setup.sh) (`bash ./setup.sh`). Packages: [requirements.txt](requirements.txt).

## Lesson

### Which axis is which, and where does the error flow?

Track array shapes and memory placement with text-shaped tensors, expose axis
mistakes, and check the gradients PyTorch calculates.
[Notebook](02-tensors-and-autograd.ipynb)

Why selecting, regrouping, moving, and contracting axes are different jobs,
told without code.
[Theory notes](notes/02-tensors-and-autograd-theory.md)
