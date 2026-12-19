# Stage 04: Transformers

**Previous:** [Stage 03 · Language-Model Foundations](../03-language-model-foundations/README.md)

**Current:** Stage 04 · Transformers

**Next:** [Stage 05 · LLM Training](../05-llm-training/README.md)

This track picks up where Stage 03 ended: averaged embedding rows forget word order ([03A](../03-language-model-foundations/03-language-models/03A-training-skeleton-and-word-objectives.ipynb)), and a writer that sees only one final summary note can lose early details ([03C](../03-language-model-foundations/03-language-models/03C-recurrent-encoder-decoder-to-attention.ipynb)). It follows one idea all the way through a Transformer: expose the need for position, let attention exchange information, let feed-forward layers refine each token, turn final vectors into vocabulary scores, and use prediction error to improve every learned step.

The first chapters use small sentences such as `the cat sat on the mat` because the mechanism should be understandable without a fictional business wrapper. Later chapters use the repository's local text corpus only when real data artifacts are necessary to build and train a small base model.

## Setup

Run `setup.ps1` on Windows or `setup.sh` on Linux/macOS. Either script creates or reuses this stage's `.venv`, installs the adjacent `requirements.txt`, registers the stage-unique `learning-04-transformers` Jupyter kernel, and assigns it to every notebook in this directory. Every notebook starts in a fresh kernel.
[setup.ps1](setup.ps1) (Windows) · [setup.sh](setup.sh) (Linux/macOS) · [requirements.txt](requirements.txt)

## Main lessons, in order

Each Part has a notebook you run and, for most Parts, short handwritten theory notes
that tell the same story without code.

Tokens, IDs, and trainable embedding rows are taught once, in Stage 03's
[tokenization and embeddings chapter](../03-language-model-foundations/02-tokenization-and-embeddings/README.md).
This track starts where that story left off: an average of word rows cannot tell
`the cat sat on the mat` from `the mat sat on the cat`.

### Part 1 — Attention, position, and RoPE

Lets each position pull useful information from the others, explains why finding a clue
and delivering it use different views, then adds word order with position and RoPE.
It closes the attention story by measuring the limitation of one shared set of mixing
weights and running the same lookup in parallel: multi-head attention.
Section 7 follows three steps: eight feature comparisons become one score per token pair;
one softmax weight scales a whole source value vector; independent head recipes fill
separate slices of the current word's joined row. Three code-drawn figures, made by
[make_score_figures.py](scripts/make_score_figures.py) from the notebook's own numbers,
match the text step by step: eight comparisons, where the 8 goes, and one weight as one knob.
Minimal SVG animations use large text in fixed rows: only numbers and the current step
change. A knob animation shows one weight scaling every number in a value vector, then
one knob per head. The animations have no raster frames, backdrops, cards, or moving boxes.
The slice labels apply before learned output mixing, not to fixed semantic input slots.
[Notebook](01-attention-and-position.ipynb) · [Theory notes](notes/01-attention-and-position-theory.md)

Each idea has a `# Compute:` cell holding the mechanism (attention, position, RoPE, scaling)
in plain loops and small functions, followed by a `# Draw:` cell that only calls the
[plot and animation helpers](lib/attention_visuals.py). Basic Python is enough to read the Compute cells.
Section 7's clean animations and slice-mixing helpers live in
[attention_slices.py](lib/attention_slices.py), its hand-set toy numbers in
[score_walkthrough.py](lib/score_walkthrough.py), and
Section 6's score-scaling experiments (stretched scores, wider vectors) live in
[score_scaling.py](lib/score_scaling.py); the notebook contains only short Draw calls.
Rerun setup to reload edited helpers.
The setup cell finds these helpers whether the kernel starts at the repository root
or in this stage folder; there is no need to change the working directory.

### Part 2 — The complete Transformer block

Reuses Part 1's multi-head attention, implements its full split-and-combine step, then
adds private per-word processing and protected learning paths in one reusable block.
It turns the output into word scores and a loss, names the three ways to wire a stack of blocks
(encoder-only, decoder-only, encoder-decoder), and builds a small encoder-decoder end to end on a downloaded public-domain book.
Section 6 builds the data steps by hand (`make_pairs`, `Dataset`, `collate_fn`, `DataLoader`) so each one is visible;
Section 7 swaps in ready-made parts (the Hugging Face T5 tokenizer, one `reshape` into back-to-back blocks, and `DataCollatorForSeq2Seq`
for padding and the decoder's shifted input) and spends its code on the model. The download helper is [corpus.py](lib/corpus.py).
[Notebook](02-complete-transformer-block.ipynb) · [Theory notes](notes/02-complete-transformer-block-theory.md)

### Part 3A — Why a decoder-only model works

Hides future answers during next-word practice, and keeps the rules for predicting
separate from the rules for picking the word that actually gets written.
[Notebook](03a-decoder-only-language-model-theory.ipynb) · [Theory notes](notes/03-decoder-only-language-model-theory.md)

### Part 3B — Decoder-only PyTorch lab

Implements Part 3A in PyTorch: batches of unequal sentences, next-word training, and
generation that reuses earlier work without changing its answers.
[Notebook](03b-decoder-only-language-model-lab.ipynb)

### Part 4A — Why cross-attention exists

Gives a writer access to every position of a separate source, instead of squeezing
the whole input into one pooled summary.
[Notebook](04a-encoder-decoder-and-cross-attention-theory.ipynb) · [Theory notes](notes/04-encoder-decoder-and-cross-attention-theory.md)

### Part 4B — Encoder-decoder PyTorch lab

Trains a reader-and-writer model to reverse short lists, then compares practice with
the correct earlier words against generation from its own guesses.
[Notebook](04b-encoder-decoder-and-cross-attention-lab.ipynb)

### Part 5 — Inside a modern decoder-only LLM

Looks at the block changes in current LLMs that improve scaling, long context, and
memory use, while next-word prediction stays exactly the same.
[Notebook](05-modern-decoder-only-llm.ipynb) · [Theory notes](notes/05-modern-decoder-only-llm-theory.md)

## Quick revision notes

A complete Transformer encoder-decoder in short, copyable code, using list reversal
(`7 3 4` becomes `4 3 7`) to show why the writer keeps every source note open.
[Transformer encoder-decoder](notes/04b-minimal-transformer-encoder-decoder-notes.md)

## Optional route

A shorter path for returning readers who already know text pieces, learned rows,
running memory, and reader/writer roles. Three self-contained notebooks with a readiness check.
[Focused Transformer route](focused/README.md)

## Folders

Notebook helper code, including Part 1's plots and animations.
[lib/](lib/)

Offline notebook-setup and visual-helper checks live in [tests/](tests/). From this stage folder, run
`python -m unittest tests.test_attention_visuals`.

Diagrams and animations used in the lessons. `PROMPTS.md` records how each generated image was made.
[images/](images/) · [Image prompts](images/PROMPTS.md)

The handwritten theory notes and quick revision notes listed above.
[notes/](notes/)

## Reader map: what changes in each Part

**Coming from Stage 03:** If you already know how one component reads a source and another writes a target, the [model-evolution route](../03-language-model-foundations/03-language-models/README.md) is your bridge into this track. Keep those reader/writer roles; Part 4 opens their insides and replaces recurrent updates with Transformer blocks. Standalone readers still get the complete explanation of every new mechanism here.

| Part | The question it answers | Familiarity signpost |
|---|---|---|
| 1 | How can words gather context, notice position, and use different mixing weights at once? | **New mechanism:** attention, position, and the move from one head to several; Stage 03 embedding rows are deliberate reuse. |
| 2 | How do several lookups and private token refinements become one trainable block? | **New mechanism:** complete block; attention is deliberate reuse. |
| 3A | How can a model practise next-token prediction without reading the answer? | **New mechanism:** future-blind visibility; shifting and training/generation are deliberate reuse. |
| 3B | How do those rules survive batching, generation, and saved attention history? | **Deliberate reuse:** implement and check Part 3A's contracts. |
| 4A | How can a writer look back at a separate source whenever it needs a detail? | **Deliberate reuse:** reader/writer roles; **new mechanism:** Transformer source memory and cross-attention. |
| 4B | Can a learned writer reverse `[3, 1, 4, 1]` without being given its earlier answers? | **Deliberate reuse:** implement and measure Part 4A's source-to-target route. |
| 5 | What changes inside a modern block while next-token prediction stays the same? | **New refinements** plus **deliberate reuse** of Part 1 position and Part 3 generation. |

![Five cards show how attention leads to blocks, causal writing, separate source memory, and modern refinements. Labels distinguish new work from deliberate reuse.](images/04-reader-map.png)
*You can distinguish familiar foundations from each new Transformer mechanism.*


### History versus why we teach it now

Attention predates Transformers: recurrent reader/writer models already used it to look back at source positions. The original Transformer was encoder-decoder. We teach decoder-only first because one growing sequence makes the visibility rule easier to isolate before adding separate source memory. That is a dependency choice, not a historical timeline. Sequence-to-sequence, or *seq2seq*, names a task family: read one sequence and write another. It is not a synonym for Transformer; recurrent models can perform that task too.

## The Learning Spine

Keep this path in view throughout the track:

```text
text
-> tokens and token IDs
-> token embeddings + position
-> Q/K/V attention: gather useful context
-> feed-forward network: refine each token privately
-> vocabulary logits and probabilities
-> next-token prediction and loss
-> backpropagation updates embeddings, attention, FFNs, and the output head
```

Every chapter zooms in on part of this path, then reconnects it to the whole. Equations appear only after the corresponding information movement is visible in words, shapes, or a measured example.

## Entry Check: Full Route or Shortcut

Before Part 1, choose the route that matches your current memory:

- **Full route:** complete [Stage 02 · PyTorch Foundations](../02-pytorch-foundations/README.md), then
  [Stage 03](../03-language-model-foundations/README.md): 02A tokenization → 02B embeddings → 03A → 03B → 03C.
- **Shortcut route:** run the
  [PyTorch Training Skeleton refresher](../02-pytorch-foundations/quick-refresher/pytorch-training-skeleton.ipynb).
  If its readiness check passes, continue through
  [Stage 03](../03-language-model-foundations/README.md) and return here.

Part 1 rebuilds `the cat sat on the mat` with a small hand-written embedding table, so every
attention score can be inspected in a fresh kernel. It does not reteach tokenization, `nn.Module`,
`DataLoader`, loss, backward, or optimizer responsibilities; the refresher is the quick recovery
point for those mechanics.

| Part | Artifact | Start with the job | End with the evidence |
|---|---|---|---|
| [1. Attention, Position, and RoPE](01-attention-and-position.ipynb) · [Theory](notes/01-attention-and-position-theory.md) | Let token positions retrieve useful context | Minimal attention, permutation failure, additive position, RoPE, Q/K/V, scaling, and independent heads | Shows why one shared mixing choice can trade off clues and how separate lookups change that |
| [2. The Complete Transformer Block](02-complete-transformer-block.ipynb) · [Theory](notes/02-complete-transformer-block-theory.md) | Build one reusable shape-preserving unit | Reuse multi-head attention; add FFN, normalization, residuals, logits, loss, and backpropagation | Shared foundation for every Transformer family |
| 3A | [Decoder-Only Theory Notebook](03a-decoder-only-language-model-theory.ipynb) · [Handwritten Theory](notes/03-decoder-only-language-model-theory.md) | Make one growing tape future-blind | Causal objective, shifted labels, three mask jobs, serial generation, temperature/top-k, and cache economics |
| 3B | [Decoder-Only PyTorch Lab](03b-decoder-only-language-model-lab.ipynb) | Implement the Part 3A contracts | `Dataset`/`DataLoader`/collation, loss flattening, generation boundaries, and cache parity |
| 4A | [Encoder-Decoder Theory Notebook](04a-encoder-decoder-and-cross-attention-theory.ipynb) · [Handwritten Theory](notes/04-encoder-decoder-and-cross-attention-theory.md) | Read one sequence and write another | Mean-pooling bottleneck, addressable source memory, cross-attention, exposure bias, and cache roles |
| 4B | [Encoder-Decoder PyTorch Lab](04b-encoder-decoder-and-cross-attention-lab.ipynb) | Make source-to-target routing inspectable | Reversal training, rectangular cross-attention, learned routing, and teacher-forced/free-running evaluation |
| [5. Modern Decoder-Only LLM](05-modern-decoder-only-llm.ipynb) · [Theory](notes/05-modern-decoder-only-llm-theory.md) | Keep next-token prediction but improve the block | RMSNorm, RoPE, grouped-query attention, and SwiGLU | Better training and inference trade-offs at current LLM scale |

## Architecture Choice in One View

| Family | What it does | How information moves | Ideal when |
|---|---|---|---|
| Encoder-only | Produces contextual representations of a complete input | Every input token can read every other input token | Classification, tagging, extraction, and retrieval embeddings |
| Decoder-only | Predicts and appends the next token | Each token can read only the prefix to its left | Continuation, chat, code generation, and general autoregressive tasks |
| Encoder-decoder | Reads a source, then generates a separate target | A bidirectional reader builds source memory; a causal writer queries it with cross-attention | Translation, summarization, and source-to-target transformation |

### What is inside each block family?

Self-attention means looking among positions in the same stream. Causal means a writing position cannot look into its future. Cross-attention means the writer looks into a separate source memory. A feed-forward network (FFN) then refines each position privately.

| Block family | Main operations in order | Where it can look |
|---|---|---|
| Encoder | Self-attention, then FFN | All valid positions in the available source. |
| Decoder-only | Causal self-attention, then FFN | The current position and earlier positions on one growing tape. |
| Encoder-decoder writer | Causal self-attention, cross-attention, then FFN | Earlier target context first; separate source memory next. |

This table isolates the information-moving steps. The residual paths that carry earlier states onward and normalization steps that control their scale remain part of the full blocks taught below; they are not removed.

![Encoder and decoder-only blocks each have attention then a feed-forward step. A source-conditioned writer adds cross-attention between its causal self-attention and feed-forward step.](images/04-block-family-comparison.png)
*The writer with a separate source has one extra place to look: cross-attention.*


Stage 04 ends with a complete modern decoder-only architecture. Continue to
[Stage 05 · LLM Training](../05-llm-training/README.md) to build its pretraining data contract,
train from random weights, and package resumable evidence.

## One Required Bounded Intervention per Chapter

Each row is one intervention, not a worksheet. Predict first; change only the named variable; run
the named notebook section; measure the stated output; diagnose the mechanism; then write one
sentence saying whether that evidence supports the bounded claim.

| Chapter | Runnable section and one-variable test | Bounded claim to judge |
|---|---|---|
| 1 | [`01-attention-and-position.ipynb`](01-attention-and-position.ipynb), **“Chapter 1 Checkpoint”**: change only the minimal-attention query from `cat` to `mat`; measure the strongest non-self route | changing the query changes contextual routing |
| 2 | [`02-complete-transformer-block.ipynb`](02-complete-transformer-block.ipynb), **“Chapter 2 Checkpoint”**: change only `NUM_HEADS` from `4` to `2`; measure head width and score-table shape | head count repartitions a fixed model width |
| 3 | [`03b-decoder-only-language-model-lab.ipynb`](03b-decoder-only-language-model-lab.ipynb), **“Part 3B scorecard”**: change only `top_k` from `3` to `2`; measure the removed candidate | top-k changes the allowed sampling set, not learned weights |
| 4 | [`04b-encoder-decoder-and-cross-attention-lab.ipynb`](04b-encoder-decoder-and-cross-attention-lab.ipynb), **“Part 4B scorecard”**: change only `SOURCE_LENGTH` from `4` to `5`; measure cross-attention shape | source length changes the addressable memory axis |
| 5 | [`05-modern-decoder-only-llm.ipynb`](05-modern-decoder-only-llm.ipynb), **GQA “Your turn”**: change only `trial_kv_heads` among `1, 2, 4, 8`; measure cache elements | fewer KV heads reduce cache state while query-head count stays fixed |
