# Chapter 01: The Deep-Learning Map

Start here: theory and pictures first, then small experiments that teach a model
to correct a curved sensor response. Each experiment explains the idea before
the code. Batching and checkpoints come later.

**Next:** [Tensors and Autograd](../02-tensors-and-autograd/README.md).
Already know the loop? Use the [quick refresher](../quick-refresher/README.md) to find gaps, not to skip unfamiliar lifecycle topics.

## Setup

Run from this directory: [Windows](setup.ps1) (`.\setup.ps1`) or
[Linux/macOS](setup.sh) (`bash ./setup.sh`). Packages: [requirements.txt](requirements.txt).

## Lesson

### How does a model correct its own guesses?

Theory and illustrated intuition, then code: examples, shapes, guesses, loss,
feedback, updates, and inference in one tiny learning run.
[Notebook](01-deep-learning-map.ipynb)

The same story in short prose, without code: why prediction, loss, backward, and
update are separate jobs.
[Theory notes](notes/01-deep-learning-map-theory.md)

## Folders

Three Foundry-generated illustrations and a measured before/after chart; viewing
them needs no Azure connection. To regenerate the illustrations, use the
[existing generator](../../03-language-model-foundations/03-language-models/scripts/generate_illustrations.py)
with the chapter's [prompt manifest](images/01-illustration-prompts.json).
[images/](images/)
