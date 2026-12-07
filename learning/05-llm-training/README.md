# Stage 05: LLM Training

Stage 04 built the model. This stage teaches it from a real stream of text and
asks what you must keep so the run can be trusted, paused, resumed and reloaded:
where the data came from, which examples were held back, the full pause state and
the final saved package.

**Before this:** [Stage 04 · Transformers](../04-transformers/README.md).
**After this:** [Stage 06 · LLM Fine-Tuning](../06-llm-finetuning/README.md).

## Setup

Creates or reuses this stage's `.venv`, installs the packages in
`requirements.txt`, registers the `learning-05-llm-training` notebook kernel and
assigns it to every main and optional notebook. Run once, then pick that kernel.
[setup.ps1](setup.ps1) (Windows) · [setup.sh](setup.sh) (Linux/macOS) · [requirements.txt](requirements.txt)

The default Part 3 settings are small enough for a CPU. They prove the mechanics
and that the saved files are complete; they do not claim the model learned broad
knowledge, reasoning or assistant behaviour.

## Main lessons, in order

Run Parts 1–3 in order. They pass work to each other only through checked files
under `artifacts/base-lm/`. Part 1 rebuilds the model design from Stage 04's final
version, and the later parts add to the same package.

### Part 1 — Build the pretraining data stream

What text will the model actually practise on? Splits documents into training and
held-back sets, handles duplicates, fits the tokenizer, marks where each document
ends, packs tokens into fixed blocks and records where every piece came from.
[Notebook](01-pretraining-data-pipeline.ipynb)

The same story without code: how duplicates, source history and document
boundaries limit what a training run can later claim.
[Theory notes](notes/01-pretraining-data-pipeline-theory.md)

### Part 2 — What pretraining must preserve

What makes a training run trustworthy? Walks through one weight update, choosing
a model on examples it never trained on, and what a pause must save so the run
resumes exactly where it stopped.
[Notebook](02-pretraining-theory.ipynb)

Why "the loss went down", "this model is the best one" and "the resume was exact"
each need different evidence.
[Theory notes](notes/02-pretraining-theory.md)

### Part 3 — Pretrain a base model (PyTorch lab)

Trains a model from random weights, pauses and resumes it, checks the resumed run
matches, and reloads the final package together with its data history.
[Notebook](03-pretrain-a-base-model-lab.ipynb)

## Optional labs

The same manual training loop rewritten with Lightning, showing which jobs the
framework takes over and which decisions are still yours.
[Lightning translation](optional/lightning/training-a-base-model-with-lightning.ipynb)

Checks the finished data, model, training, evaluation, package and resume
contracts of a small model without changing the main lessons' files.
[Full-model audit](optional/full-model-audit/tiny-transformer-for-ai-engineers.ipynb)

A short map of both optional labs.
[optional/](optional/README.md)

## Evidence ladder

Use these labels without promoting one into another: **Implemented source**,
**Local fixture**, **Local measured**, **Modeled or simulated**,
**Customer-validated**, **Live-cloud validated**, and **Independently reviewed**.
Parts 1–3 can produce mechanics evidence up to the first four rungs. They do not
supply the last three.

## One required bounded intervention per part

Predict first; change only the named variable; measure; diagnose; then state
whether the bounded claim is supported.

| Part | Runnable section and one-variable test | Evidence-safe claim to judge |
|---|---|---|
| 1 | [`01-pretraining-data-pipeline.ipynb`](01-pretraining-data-pipeline.ipynb), **“Insert Explicit Document Boundaries”**: change only `preview_chars`; measure the EOD token count and boundary decode | **Local measured mechanics:** preview width does not remove the atomic EOD boundary |
| 2 | [`02-pretraining-theory.ipynb`](02-pretraining-theory.ipynb), **“Validation chooses; training loss diagnoses”**: change only AdamW `lr` from `0.08` to `0.02`; measure final train and validation loss | **Local measured mechanics:** the update policy changes the measured trajectory; one miniature run does not establish general capability |
| 3 | [`03-pretrain-a-base-model-lab.ipynb`](03-pretrain-a-base-model-lab.ipynb), **“Same Mechanism, Larger Budget”**: double only the `100M` profile's `tokens_per_step`; measure estimated state memory and rough FLOPs | **Modeled or simulated:** token budget changes estimated compute while parameter-state memory stays fixed; this is not a live hardware result |

## Folders

Handwritten theory companions for Parts 1 and 2.
[notes/](notes/)

Two optional labs that revisit the training loop through a framework or an audit.
[optional/](optional/)
