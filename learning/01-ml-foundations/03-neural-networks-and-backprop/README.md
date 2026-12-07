# Chapter 03: Neural Networks and Backpropagation

**Start:** [SmartVal: Why Hidden Layers and Backpropagation Exist](01-smartval-neural-networks-and-backprop.ipynb).
Use XOR to see why hidden features matter, then audit a four-weight responsibility report.
Theory and NumPy experiments are together in the notebook.

The hidden coordinates `[0,0]`, `[1,0]`, and `[2,1]` make the four cases easy to read.
Those weights are hand-set, not trained. A separate one-case calculation traces output
`0.68` and loss `0.0512` back to four input-weight sensitivities, then checks them numerically.
The dropout experiment checks scaling in expectation, not a generalization improvement.

**Before this:** [ML Basics](../02-ml-basics/README.md).

## What's here

### Main lesson

Inspect four XOR cases in hidden space, trace one loss backward, and check four weight
gradients against numerical estimates.
[Notebook](01-smartval-neural-networks-and-backprop.ipynb)

### Optional

Recover a damaged synthesizer preset by tracing prediction errors back to its controls.
[Audible backpropagation capstone](optional/README.md)

### Authoring notes

Illustration briefs and integration checks for both notebooks. For authors, not a learner lesson.
[Image plan](notes/images.plan.md)

### Folders

Diagrams of the forward pass, XOR's layout, and depth versus width decision boundaries.
[images/](images/)

## Setup

- Windows: `.\setup.ps1`
- Linux or macOS: `bash ./setup.sh`

Use the shared `stage01-neural-networks` kernel for both notebooks.

**Optional:** [Melodyne audible capstone](optional/README.md), where the same chain rule
reaches four synth controls through a TensorFlow renderer. Not needed for the next stage.

**Next:** [PyTorch Foundations 01: The Deep-Learning Map](../../02-pytorch-foundations/01-deep-learning-map/01-deep-learning-map.ipynb).
The manual responsibility report becomes a real `loss.backward()` call there.
