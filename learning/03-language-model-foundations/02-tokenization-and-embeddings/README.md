# Chapter 02: Tokenization and Embeddings

Turn a pet-sitter's note into pieces, integer addresses, and learned rows.
Then check why blank batch slots must not count as evidence.

**Before this:** [Chapter 01 — Sequence memory](../01-sequence-memory/README.md).
**After this:** [Chapter 03 — Language models](../03-language-models/README.md).

## Before you start

Use [Stage 02 — PyTorch Foundations](../../02-pytorch-foundations/README.md), or the
[training-loop refresher](../../02-pytorch-foundations/quick-refresher/pytorch-training-skeleton.ipynb)
if you can pass its closing check.
[Chapter 01B](../01-sequence-memory/01B-sequence-memory-pytorch-lab.ipynb) already used
IDs, shifted targets, and masks to study memory; here you explain and test those choices.

## Setup

From this directory, run [`setup.ps1`](setup.ps1) on Windows or [`setup.sh`](setup.sh) on
Linux/macOS. It creates a chapter `.venv`, installs [requirements](requirements.txt),
and assigns kernel `stage03-language-model-02-tokenization`.
Restart and run each notebook independently. The lab uses GPT-2's tokenizer, not its
pretrained model weights; `tiktoken` may fetch its vocabulary on first use.

## Main lessons, in order

Each notebook covers one topic, and every idea is followed straight away by the code that checks it.

### 02A — Tokenization: text into pieces and IDs

How does an unfamiliar word become something a model can use? Opens with a picture of the
whole route from text to trainable vectors, measures letters against whole words, builds a
frequency-sorted whole-word tokenizer, then a small `BPETokenizer` class step by step (start
from letters, count, glue, remember). It replays the learned glue steps on the unseen
`sleepyhead`, tries a smaller merge budget, and finishes inside GPT-2's real tokenizer
with `tiktoken`.
[Notebook](02A-tokenization.ipynb) · [Theory notes](notes/02A-tokenization-theory.md)

### 02B — Embeddings: from an ID to numbers that learn

What does an ID fetch, and how do those numbers become useful? Opens with the space-probe
analogy: names don't tell you which object is Earth-like, comparable readings do, and an
embedding is a word's readings. Then gives `cat`, `dog` and `sat` hand-picked readings (the ID picks a row; one-hot checklists
put every pair equally far apart, readings put `cat` next to `dog`), then trains an
embedding table on six supplied practice cards. It explains why a table can't be trained by itself
(nothing to check its numbers against, only the guesses they lead to), then shows `cat` and `dog`
rows end up pointing the same way while answer-only rows never move, leading into CBOW in 03A.
It closes with the ingredient-and-dish picture: `bark` has one stored row, and later
layers add the meaning each sentence needs. Padding is
left to Stage 04 Part 3A, where batches first need it.
[Notebook](02B-embeddings.ipynb) · [Theory notes](notes/02B-embeddings-theory.md)

## Follow the embedding thread without backtracking

Each notebook includes a self-contained carry-in, the same pipeline map, and
experiment-state labels. Earlier links are references, not a request to recover
missing values or kernel state.

| Step | New question | What carries forward |
|---|---|---|
| [01B](../01-sequence-memory/01B-sequence-memory-pytorch-lab.ipynb) | Can fixed note IDs feed a trainable sequence reader? | Lookup supplies rows; the LSTM supplies phrase memory |
| [02A](02A-tokenization.ipynb) | Where do IDs come from, even for unseen words? | BPE pieces and stable IDs for the pet notes |
| [02B](02B-embeddings.ipynb) | What does an ID fetch, and what feedback makes it useful? | The hand-picked **readings table** (`cat`, `dog`, `sat`), then the **learning game**, `cat/dog -> sat/slept; bird -> flew/sang`, trains fresh rows on six supplied cards |
| [03A](../03-language-models/03A-training-skeleton-and-word-objectives.ipynb) | How can text supply the practice questions? | The same cat sentence connects lookup, pooling, and different objectives |

Hand-picked, random, and trained tables are marked separately. The
readings table is an arithmetic close-up, not another training corpus; the GPT-2
tokenizer, controlled learning game, and later story models have separate vocabularies.

IDs are registry numbers; embeddings are stored profiles across abstract learned
sensor channels. These are not literal astronomical measurements. The profile and
numeric-trace diagrams can be rebuilt offline with the
[sensor diagram renderer](../03-language-models/scripts/generate_sensor_analogy_diagrams.py).

## Code layout

The two toy tokenizers live in [lib/toy_tokenizers.py](lib/toy_tokenizers.py):
`FrequencySortedTokenizer` (one ID per whole word, most common first) and `BPETokenizer`
(start from letters, keep gluing the most common neighbouring pair). Code that only draws
lives in `lib/` too, so the notebooks show just the ideas:
[lib/bpe_animation.py](lib/bpe_animation.py) (02A's round-by-round BPE animation) and
[lib/embedding_plots.py](lib/embedding_plots.py) (02B's direction plot).
Checks live in [tests/](tests/) rather than in the notebooks:
[test_notebooks.py](tests/test_notebooks.py) runs both notebooks and asserts the facts their prose
relies on, and [test_toy_tokenizers.py](tests/test_toy_tokenizers.py) keeps 02A's inline classes in
sync with the module. Run them from this directory:
`.\.venv\Scripts\python.exe -m unittest discover -s tests -t .`

## Folders

Diagrams used in both notebooks, plus the
[illustration manifest](images/02-illustration-prompts.json) that records each prompt
and its accuracy checks. Regenerating an illustration uses the existing
[image generator](../03-language-models/scripts/generate_illustrations.py), Azure CLI sign-in,
and the deployment's normal charges. Running the notebooks doesn't call an image service.
[images/](images/)

Code-free companions to the two notebooks.
[notes/](notes/)

## Continue

[Chapter 03 — Language Models](../03-language-models/README.md) starts with
[03A](../03-language-models/03A-training-skeleton-and-word-objectives.ipynb) ·
[theory notes](../03-language-models/notes/03A-training-skeleton-and-word-objectives-theory.md),
which asks how ordinary text can supply the practice questions that train those rows.
