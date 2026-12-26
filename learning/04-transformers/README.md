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
and delivering it use different views, then adds word order. Position is built up one failure at a time:
counting words drowns them in big numbers, fails on unseen lengths and cannot see distance (Section 2.1);
waves stay between -1 and +1 (2.2); clock hands that turn at different speeds give every position its own signature (2.3);
and a dot product of two such word vectors keeps only the gap between the positions (2.4). A few pictures (a point on a wheel,
clock hands, which positions share a value on each hand) carry that story, and the sections after 2.5 show why adding position
before the query and key projections can blur the gap. That gap is what RoPE then keeps where a query meets a key
(Section 3; the full layer is built in Parts 2 and 6). Along the way the notebook answers two basic questions: why a word scores itself, and why the value gets its
own conversion. Its animations come with play, pause and step controls.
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
The counter-versus-waves picture of Section 2.2 is drawn by `plot_counter_versus_waves` in the same file.
Section 7's clean animations and slice-mixing helpers live in
[attention_slices.py](lib/attention_slices.py), its hand-set toy numbers in
[score_walkthrough.py](lib/score_walkthrough.py), and
Section 6's score-scaling experiments (stretched scores, wider vectors) live in
[score_scaling.py](lib/score_scaling.py); the notebook contains only short Draw calls.
Rerun setup to reload edited helpers.
The setup cell finds these helpers whether the kernel starts at the repository root
or in this stage folder; there is no need to change the working directory.

### Part 2 — The complete Transformer block

The parts every Transformer shares, and the three ways to wire them. It opens with a typical Transformer code layout
(attention, feed-forward network, residual and normalization, layers, initialization, wiring) and follows that layout one
piece at a time. A short glossary names the basic object once (a *word vector*: one list of numbers per word). Section 1 completes Part 1's attention with a labelled-slot check that shows where each word's numbers
go when words and heads swap axes, and a drawn figure shows why that swap comes before `Q @ K.transpose(-2, -1)`, then
follows V blending back into joined slices; 1.1 explains how RoPE turns pairs of query and key numbers with place. The
pipeline image uses two sentences of width 8; the code uses one of width 16, and a shape table connects them. Illustrated
head roles and feature meanings are examples, not learned findings. Section 2 adds the shared per-word FFN, Section 3
the residual paths, normalization and dropout (with a picture of the running vector each word carries, and where dropout sits in a real layer), and Section 4 rewrites the same pieces the way real code writes them (one
attention class for both self- and cross-attention, `FeedForward`, `EncoderLayer`, `DecoderLayer`). Section 5 explains
two starting-weight problems in plain English: twin units that never differ, and signals that whisper or shout as layers
add up a crowd of inputs. Diagrams carry the intuition; the only code is a short `__init__` example showing where
Xavier-style initialization is called; fan-in and fan-out, the range of starting numbers and a checklist that fills in as the
section proceeds keep it organised. Section 6 shows who may look at whom in each wiring, the padding mask every wiring
needs, what an encoder hands over and what a decoder produces, and what each wiring is graded on (the same loss mechanics,
different positions and answers). Nothing family-specific is trained here: the headline classifier and the masked-word
preview live in Part 3, the next-word loss in Part 4, and cross-attention and the Wikipedia writer in Part 5.

The notebook's code cells hold only learning code: no plotting. Its charts (attention heads,
LayerNorm, the block's corrections, the residual test, the wiring masks) are saved
images in [images/](images/), drawn by [make_part2_figures.py](scripts/make_part2_figures.py) from the
notebooks' own cells, so they always show their real numbers. Rerun it from this folder with
`python scripts/make_part2_figures.py`; add `--with-dropout-curve` to repeat the dropout training (a few minutes).
Section 1.1 is drawn the same way by [make_rope_figures.py](scripts/make_rope_figures.py), which runs torchtune's own
`RotaryPositionalEmbeddings` on a 16-number head. Sections 1 to 3 use plain word rows with no position signal.
[Notebook](02-complete-transformer-block.ipynb) · [Theory notes](notes/02-complete-transformer-block-theory.md)

### Part 3 — Encoder-only models: learn by filling blanks first

The reader. The chapter opens with why an encoder is not trained on labels alone, then Section 1 follows a news headline through column-wise averaging, raw category scores, softmax
probabilities, cross-entropy, and feedback to the encoder; it uses original headlines and measured untrained outputs,
not a classification benchmark, with a MAI diagram. That classifier learned from a known label for every lesson, which is
not how real encoder-only models start, and 1.5 previews the real way: hide words behind `[MASK]` and grade only the hidden
position. The rest of Part 3 begins with the cost of needing labels: an encoder trained from random numbers on a few labeled
Wikipedia place paragraphs. It then hides words, grades only the hidden positions, pretrains by guessing them
on unlabeled text, reads real guesses, and tests that the encoder uses words on both sides of a blank. Finally it swaps the
guessing layer for a category layer and compares the same few labels from random numbers and from the pretrained encoder.
In the measured toy run the pretrained encoder with one label per kind matched what random numbers needed five to reach; the
edge was gone by 25. The starting readout ideas come from IBM Skills Network's *Applying Transformers for Classification*
lab, rewritten around this chapter's example. It comes first among the three families because an encoder needs no
visibility rule: every word sees every word. Part 4 then takes the reader away and asks what rule the writer needs.
[Notebook](03-encoder-only-masked-language-model.ipynb) · [Theory notes](notes/03-encoder-only-masked-language-model-theory.md)

### Part 4 — One growing page, the decoder-only model

Where Part 3 kept the reader, this part takes it away and keeps the writer. Section 1 follows six visible next-word
questions through a plain block loop, reads every candidate score, tests how the correct-word penalty responds to
one changed score, and checks backward feedback without pretending that weights have already been updated. Then it shows
that a model reading its own page can cheat unless later words are hidden (including a check against PyTorch's
`generate_square_subsequent_mask`), measures that against the lowest loss an honest guesser
could reach, pads batches safely, writes one word at a time (greedy, temperature, top-k), and
ends with the cost of re-reading the page for every new word.
The padding check distinguishes causal visibility, padded-key visibility, and ignored loss targets rather than treating them as one mask.
[Notebook](04-decoder-only-language-model.ipynb) · [Theory notes](notes/04-decoder-only-language-model-theory.md)

### Part 5 — Does the writer use its source?

Section 1 shows cross-attention in the open: a writer's word vectors ask a reader's separate note vectors, giving a writer-by-source
weight table. Section 2 builds text windows and batches by hand; Section 3 uses the T5 tokenizer and
`DataCollatorForSeq2Seq`, then trains a small encoder-decoder from scratch on about 960 short opening paragraphs of
Wikipedia place articles. It holds back whole articles, uses 348 weight updates (about 80 seconds on a four-thread CPU),
and compares untrained with trained writing on the first three held-back blocks. A measured run
reached 43.3% next-token accuracy and wrote the articles' sentence frame, but invented the facts
(for example a different state than the beginning named); this is narrow style learning, not
knowledge. Section 2 keeps the public-domain book for its window-cutting walkthrough. Both text
sources are fetched once into the git-ignored `data/` folder by [corpus.py](lib/corpus.py); the
Wikipedia text is used under CC BY-SA 4.0 and is not redistributed here. Section 3 also compares dropout settings:
without dropout the held-back loss turned upward after epoch 7, while dropout 0.1 and 0.2 were still improving at epoch 10.
It uses torchtune's RoPE, not a second handwritten implementation. Only the tokenizer vocabulary is reused, not
pretrained model weights.

Sections 4 to 10 then ask whether the writer really uses its source, on a reversal job where the source decides every answer.
Tests the writer with somebody else's source, compares a row per source word with one
averaged note, scores practice against writing, and reads the cross-attention table.
A tiny order-collision check separates averaging raw word rows plus position patterns from averaging the reader's already contextual rows.
[Notebook](05-encoder-decoder-and-cross-attention.ipynb) · [Theory notes](notes/05-encoder-decoder-and-cross-attention-theory.md)

### Part 6 — Inside a modern decoder-only LLM

Looks at the block changes in current LLMs that improve scaling, long context, and
memory use, while next-word prediction stays exactly the same. It also builds the
KV cache that answers Part 4's re-reading complaint.
The cache explanation contrasts full-page square scores with the one-query-by-prefix rectangle and explains why visibility must use real token positions.
[Notebook](06-modern-decoder-only-llm.ipynb) · [Theory notes](notes/06-modern-decoder-only-llm-theory.md)

## Quick revision notes

A complete Transformer encoder-decoder in short, copyable code, using list reversal
(`7 3 4` becomes `4 3 7`) to show why the writer keeps every source note open.
[Transformer encoder-decoder](notes/05-minimal-transformer-encoder-decoder-notes.md)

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

**Coming from Stage 03:** If you already know how one component reads a source and another writes a target, the [model-evolution route](../03-language-model-foundations/03-language-models/README.md) is your bridge into this track. Keep those reader/writer roles; Part 5 opens their insides and replaces recurrent updates with Transformer blocks. Standalone readers still get the complete explanation of every new mechanism here.

| Part | The question it answers | Familiarity signpost |
|---|---|---|
| 1 | How can words gather context, notice position, and use different mixing weights at once? | **New mechanism:** attention, position, and the move from one head to several; Stage 03 embedding rows are deliberate reuse. |
| 2 | How do several lookups and private token refinements become one trainable block, and how is that block wired? | **New mechanism:** complete block and the three wirings; attention is deliberate reuse. |
| 3 | Where do an encoder's labels come from, and what does learning without them buy? | **Deliberate reuse:** Part 2's reader layers; **new mechanism:** the average-then-classify recipe, masked-word pretraining, graded only at hidden positions, then a head swap, measured against training from random numbers. |
| 4 | How can one stack learn to continue text without seeing the word it is guessing? | **Deliberate reuse:** Part 2's layers without the reader; **new mechanism:** the next-word loss with shifted lessons, the causal rule, shown by a cheating experiment and an honest-loss floor. |
| 5 | Does a writer really use the separate source it can look at? | **Deliberate reuse:** Part 2's encoder and decoder layers; **new mechanism:** cross-attention, text windows and a from-scratch Wikipedia writer; **new evidence:** wrong-source and one-note tests, practice versus writing, and the cross-attention table. |
| 6 | What changes inside a modern block while next-token prediction stays the same? | **New refinements** plus **deliberate reuse** of Part 1 position and Part 4 generation; a KV cache answers Part 4's re-reading complaint. |

![Six cards show the route: attention, the block, the reader that learns by filling blanks, the writer on one growing page, the reader and writer together, and the modern block. Colors distinguish new mechanisms from deliberate reuse.](images/04-reader-map.png)
*You can distinguish familiar foundations from each new Transformer mechanism.*


### History versus why we teach it now

Attention predates Transformers: recurrent reader/writer models already used it to look back at source positions. The original Transformer was encoder-decoder. We teach the encoder-only reader first because it needs no visibility rule: every word sees every word. The decoder-only writer comes next because one growing sequence makes the causal rule easy to isolate before separate source memory is added, and the encoder-decoder comes after both because it combines them. That is a dependency choice, not a historical timeline. Sequence-to-sequence, or *seq2seq*, names a task family: read one sequence and write another. It is not a synonym for Transformer; recurrent models can perform that task too.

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
| [3. Encoder-Only Models](03-encoder-only-masked-language-model.ipynb) · [Theory](notes/03-encoder-only-masked-language-model-theory.md) | Teach a reader from unlabeled text, then specialize it with few labels | Few-label baseline, masked-word pretraining with a hidden-positions-only loss, real guesses, the both-sides test, the head swap | The pretrained encoder with one label per kind matched random-start training with five; the edge vanished at 25 |
| [4. Decoder-Only Language Model](04-decoder-only-language-model.ipynb) · [Handwritten Theory](notes/04-decoder-only-language-model-theory.md) | Remove the reader and let one page continue itself | Shifted lessons, the lowest honest loss, the causal rule on versus off, right padding, and greedy and sampled writing | Cheating drives the loss far below what an honest guesser can reach; honest training settles on it |
| [5. Encoder-Decoder and Cross-Attention](05-encoder-decoder-and-cross-attention.ipynb) · [Handwritten Theory](notes/05-encoder-decoder-and-cross-attention-theory.md) | Check that a writer really uses a separate source | A reversal job, a wrong-source test, a row per source word versus one averaged note, practice versus writing, and the cross-attention table | A swapped source drops accuracy to guessing; the cross-attention table mirrors the source |
| [6. Modern Decoder-Only LLM](06-modern-decoder-only-llm.ipynb) · [Theory](notes/06-modern-decoder-only-llm-theory.md) | Keep next-token prediction but improve the block | RMSNorm, RoPE, grouped-query attention, SwiGLU, and a KV cache | Better training and inference trade-offs at current LLM scale |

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
| Decoder-only | Causal self-attention, then FFN | The current position and earlier positions on one growing page. |
| Encoder-decoder writer | Causal self-attention, cross-attention, then FFN | Earlier target context first; separate source memory next. |

This table isolates the information-moving steps. The residual paths that carry earlier states onward and normalization steps that control their scale remain part of the full blocks taught below; they are not removed.

![Encoder and decoder-only blocks each have attention then a feed-forward step. A source-conditioned writer adds cross-attention between its causal self-attention and feed-forward step.](images/04-block-family-comparison.png)
*The writer with a separate source has one extra place to look: cross-attention.*


Stage 04 follows three model families from one block, in this order. **Reader (encoder-only):** Part 3. **Writer
(decoder-only):** Part 4, with its modern form in Part 6. **Reader then writer (encoder-decoder):** Part 5. The route ends
with a complete modern decoder-only architecture. Continue to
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
| 3 | [`03-encoder-only-masked-language-model.ipynb`](03-encoder-only-masked-language-model.ipynb), **Section 3.2 “Your turn”**: change only `PRETRAIN_STEPS` from `1500` to `300`; measure the one-label accuracy | less pretraining shrinks the edge over a random start, but does not remove it |
| 4 | [`04-decoder-only-language-model.ipynb`](04-decoder-only-language-model.ipynb), **“Chapter 4 Checkpoint”**: change only `ANIMALS` to `["cat"] * 2 + ["dog"] * 2`; measure the floor | the floor measures how unpredictable the text is, not how good the model is |
| 5 | [`05-encoder-decoder-and-cross-attention.ipynb`](05-encoder-decoder-and-cross-attention.ipynb), **“Chapter 5 Checkpoint”**: change only `ONE_NOTE_EPOCHS` from `12` to `36`; measure whole-answer accuracy | more training alone may not let one averaged note match a row per source word |
| 6 | [`06-modern-decoder-only-llm.ipynb`](06-modern-decoder-only-llm.ipynb), **GQA “Your turn”**: change only `trial_kv_heads` among `1, 2, 4, 8`; measure cache elements | fewer KV heads reduce cache state while query-head count stays fixed |
