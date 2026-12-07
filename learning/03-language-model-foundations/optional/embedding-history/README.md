# Optional Embedding History

Trace word representations up to the point where a word needs different meanings in
different sentences. Optional background, not a search or sentiment lab.

**Before this:** [Chapter 02 — Tokenization and embeddings](../../02-tokenization-and-embeddings/README.md).
**Return to:** [Chapter 03 — Language Models](../../03-language-models/README.md).

## Setup

From this directory, run [`setup.ps1`](setup.ps1) on Windows or [`setup.sh`](setup.sh) on
Linux/macOS. It creates or reuses `.venv`, installs [requirements](requirements.txt), and
assigns kernel `stage03-language-model-optional-embedding-history`.
Use `-SkipKernel` or `--skip-kernel` if you only need the environment.

## Lesson

### 01 — From counts to static geometry

Compares one-hot and bag-of-words counts with Word2Vec and GloVe, then asks why `bank`
still gets one stored row in two different contexts: a fixed vector cannot adapt to
the sentence it is in. No separate theory companion is needed for the main route.
[Notebook](01-from-counts-to-static-geometry.ipynb)
