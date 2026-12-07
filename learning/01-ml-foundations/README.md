# Stage 01: ML Foundations

Start with a free kick, then use SmartVal to ask which predictions to trust and how a small
weight change would affect an error. This stage builds the intuition; Stage 02 gives the
training state and repeated updates explicit homes in PyTorch.

See what a prediction, an error, and a gradient actually mean before building training loops.
Each chapter has its own setup scripts.

## Required route, in order

### 01 — Mathematical Foundations for ML

Use a football free kick to see how direction, change, repeated updates, and uncertainty
become learning tools.
[Math Foundations](01-math-foundations/README.md)

### 02 — ML Basics

Separate practice data from fair tests, compare miss sizes, and choose when a probability
should trigger a flag.
[ML Basics](02-ml-basics/README.md)

### 03 — Neural Networks and Backpropagation

Turn four XOR cases into useful hidden coordinates, then check local weight sensitivities.
[Neural Networks and Backpropagation](03-neural-networks-and-backprop/README.md)

## Optional

After Chapter 03, hear the same responsibility chain restore four synthesizer controls.
It does not block the required route or Stage 02.
[Audible backpropagation lab](03-neural-networks-and-backprop/optional/README.md)

The examples stay small on purpose: the kick follows known physics; the rental listings
are synthetic; XOR's useful features are hand-chosen. The optional synth actually optimizes
four controls. Each notebook separates what its code checks from what it only explains.

**Next:** [Stage 02 — PyTorch Foundations](../02-pytorch-foundations/README.md).
You can trace an error back to its weights. Next, give those weights, gradients, and updates
explicit homes in code.
