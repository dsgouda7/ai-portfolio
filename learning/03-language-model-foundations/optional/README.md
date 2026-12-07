# Optional Language-Model Foundations

Use representation history as revision rather than a prerequisite.
Each branch has its own setup instructions.

**Main route:** [Chapter 03 — Language Models](../03-language-models/README.md).

## Branches

### Embedding history

Follows one-hot and bag-of-words counts through Word2Vec, GloVe, and the limit of one
fixed row per word. Use it after
[tokenization and embeddings](../02-tokenization-and-embeddings/README.md) if that
history helps; it isn't a prerequisite for attention.
[embedding-history/](embedding-history/README.md)

## What is not here

Search and sentiment applications are outside this branch; semantic search belongs in
the [RAG stage](../../07-rag/README.md).
