# Part 04: Data, Checkpoints, and Hyperparameters

Run [Part 03](../03-models-and-training-loops/README.md) first. Reload its fuel model, check
batch coverage, save a training-state snapshot, and compare learning rates.

Weight reload checks predictions. Saving optimizer state too does not prove the same next update;
this lab does not run an interrupted-training comparison.

**Next:** [Modern Training Lifecycle](../05-modern-training-lifecycle/README.md) adds validation and model selection.

## Setup

Requires Part 03's saved model and configuration. Run from this directory:
[Windows](setup.ps1) (`.\setup.ps1`) or [Linux/macOS](setup.sh) (`bash ./setup.sh`).
Packages: [requirements.txt](requirements.txt).

## Lesson

### Does every row arrive, and what does a save really keep?

Compare batching policies, reload weights, and write a training-state snapshot.
[Notebook](04-data-checkpoints-and-hyperparameters.ipynb)

Why matching predictions is not proof of a matching next update, told without
code.
[Theory notes](notes/04-data-checkpoints-and-hyperparameters-theory.md)

## Folders

The training-state snapshot written by the notebook.
[artifacts/](artifacts/)
