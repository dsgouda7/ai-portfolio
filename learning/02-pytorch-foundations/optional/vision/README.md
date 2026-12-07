# Optional Vision

Optional image labs reuse the module and update loop to show spatial filters and compression.
They generate small images locally; neither is required for the language route.

**Return to:** [Stage 02](../../README.md), or continue to
[Sequence Memory](../../../03-language-model-foundations/01-sequence-memory/README.md):
a compact image code does not remember earlier frames.

## Setup

Run from this directory: [Windows](setup.ps1) (`.\setup.ps1`) or
[Linux/macOS](setup.sh) (`bash ./setup.sh`). Packages: [requirements.txt](requirements.txt).

## Lessons, in order

### 01 — One detector, many places

Inspect sliding filters, feature maps, pooling, and gradient routes.
[CNN notebook](01-pytorch-cnns.ipynb)

Shared local rules, input-dependent maps, and active versus possible reach, told
without code.
[CNN theory notes](notes/01-pytorch-cnns-theory.md)

### 02 — Rebuilding an image through a small code

Measure image reconstruction against code size. This is not a VAE; no VAE
objective is trained.
[Autoencoder notebook](02-pytorch-autoencoders.ipynb)

Pixel targets, black baselines, and 32/64-value code budgets, told without code.
[Autoencoder theory notes](notes/02-pytorch-autoencoders-theory.md)
