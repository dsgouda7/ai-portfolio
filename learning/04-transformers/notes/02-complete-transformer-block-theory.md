# The Complete Transformer Block: Handwritten Theory Notes

**Picking up from Part 1:** One lookup had one shared mixing recipe. Several lookups
could keep different recipes at the same time: multi-head attention. We bring that
same attention step into this chapter. Now the question is what each word does with
the clues it gathered, and what it should keep from before.

## 1. Start with the block's job

Part 1 built attention, added position, then showed why separate lookups can help.
Multi-head attention is the attention step we reuse here. We do not first run ordinary
attention and then run multi-head attention on its result.

Gathering context is only part of the puzzle. Two questions remain:

1. **What happens after a word gathers those clues?** A small network combines features in
   each position's updated numbers into a proposed update. It uses the same learned rules at
   every position, without peeking at neighboring positions.
2. **How do we keep earlier information available through many steps?** Keep the numbers
   coming into each step and add the proposed update. This fast lane gives earlier information
   a direct route forward and training feedback a direct route backward. It does not guarantee
   that the original meaning stays unchanged.

A block packages these jobs together. It also adjusts each row's scale and offset before
attention and before the small network. The steps are:

```text
x
-> normalize -> multi-head attention -> add to x
-> normalize -> feed-forward network -> add again
```

The outer shape stays `(batch, sequence, model width)`. The meaning at each token position changes, not the number of positions or the model width.

## 2. Reuse the same attention at every position

Part 1's [mixing-instructions example](../01-attention-and-position.ipynb#7-one-lookup-one-set-of-mixing-instructions)
followed only `sat`. The module here repeats the same calculation at every position.
The new work is implementing a full layer and packaging it inside the block, not inventing
another kind of attention.

Each separate lookup is an **attention head**. It makes its own question, labels, and deliveries
(Q, K, and V), so it can produce its own set of weights over the same token positions.
**Multi-head attention** runs several such lookups in parallel. Every head receives the full
input state, converts it to narrower views, retrieves context, and returns a result. A head is
not assigned to one word: it makes a separate set of weights for every position. The results are
placed side by side, then a learned output conversion can mix them.

```text
input                    (B, S, D)
split Q/K/V              (B, H, S, D/H)
attention scores         (B, H, S, S)
weighted values          (B, H, S, D/H)
concatenate + project    (B, S, D)
```

### Give each head a word-by-feature sheet

The projected row has sixteen numbers. Split each word's row into four strips of
four, then collect the same strip from every word onto one sheet. Every head still
has every word; no sentence is split into separate groups of words.

The first arrangement is `(batch, words, heads, features)`. Move heads in front of
words so the last two axes are `(words, features)`. Matrix multiplication now
compares words inside each head. Leave the axes unchanged and it can instead
compare head strips within each word, while still producing a valid-looking tensor.

One query row of four features meets one key column of four features. Multiplying
matching features and adding them gives one score. Six query rows against six key
columns therefore give six-by-six scores per head. Softmax runs across source-word
columns; each resulting scalar weight scales a whole V row. Blending returns four
features per word and head. Joining the strips restores sixteen; the learned output
mix then crosses the head boundaries.

The implementation packs each kind of conversion into one larger matrix, then splits its output
into heads. The input itself is not cut into separate pieces before each head can see it.
Model width must divide evenly by head count. More heads are not automatically better. With model width 128, four heads give each head width 32; sixteen heads leave width 8. More heads provide more routing tables, but each table works with a narrower feature view.

For six positions and four heads, the module produces four six-by-six weight tables per
batch item, then joins and mixes the results back into the original shape. The heatmaps
come from random initialization; their differences are not evidence of learned head roles.
This block takes plain word rows from setup, with no position signal, to keep the code focused. Section 11 below explains how the later encoder-decoder gets word order from RoPE.

## 3. The FFN is each token's private workspace

Attention mixes information **across token positions**. The feed-forward network acts **inside each token position**. It never reads another row directly.

A standard FFN:

```text
model-width vector
-> wider hidden feature workspace
-> nonlinear activation
-> project back to model width
```

The same FFN weights are reused at every position. What differs is the contextual vector entering the network.

The expansion creates room for feature combinations that one linear projection cannot express. The nonlinear activation is essential: two linear layers with no nonlinearity would collapse into one linear transformation.

Memory aid: **attention communicates; the FFN computes locally.**

That solves private computation and opens a stability problem: FFN outputs can arrive with very different offsets and scales. Stack enough blocks and every sublayer would chase moving input statistics.

## 4. Residual paths preserve continuity

A sublayer should propose a useful correction, not rebuild the entire token state from scratch. Residual addition keeps the original stream and adds the sublayer output:

```text
new state = old state + proposed update
```

This gives information a direct route through depth. It also gives gradients a path that does not depend entirely on every learned transformation.

The notebook compares 24 identical transformation layers with and without residual additions. The residual version leaves a measurably stronger gradient at the original input. This does not guarantee easy optimization at any depth, but it isolates why skip paths are load-bearing.

## 5. Pre-normalization controls sublayer inputs

Layer normalization operates across one token's feature dimensions. It does not mix token positions.

The figure shifts one token by `+8` and multiplies another by `5`. Before LayerNorm their scales disagree; afterward every token has feature mean near zero and standard deviation near one. LayerNorm conditions the next computation. It does not create context.

In a pre-normalized block, normalization happens before attention and before the FFN. Each sublayer receives a controlled input scale, while the residual stream itself remains the main information path.

```text
normalize x -> attention -> add to x
normalize updated x -> FFN -> add again
```

Post-normalized Transformers place normalization after residual addition. Both arrangements exist, but pre-normalization generally gives deep models a cleaner gradient route.

Normalization stabilizes the computation. It does not create context, knowledge, or routing.

## 6. Stacking blocks changes representations, not the contract

One block performs one round of communication and private processing. Stacking blocks repeats the same contract:

```text
word embeddings
-> block 1
-> block 2
-> ...
-> final contextual vectors
```

A later layer can operate on relationships discovered by earlier layers. Sequence length and model width still remain fixed through the stack.

The final vectors are not tokens or probabilities. They are contextual feature representations waiting for a task-specific output head.

## 7. The vocabulary head produces logits

After "the cat sat on the", the last row has sixteen features, not a word.
Its largest feature is not a vocabulary ID. A learned scoring layer reads all
sixteen numbers and produces one score for each of our eight vocabulary pieces.
The same head reads every position's row; it does not select an input position
the way attention does.

For language modeling, a vocabulary head maps every final token vector to one score per vocabulary item:

```text
hidden states    (B, S, D)
vocabulary head
logits           (B, S, V)
```

Logits are unnormalized scores. Softmax can turn one position's logits into a probability distribution, but cross-entropy loss should receive raw logits for numerical stability.

In decoder training, position `i` predicts token `i + 1`. Shifted inputs and targets create many lessons from one sequence:

```text
input:   <BOS> the cat sat on  the
target:  the   cat sat on  the mat
```

A causal mask prevents each input position from reading later answer tokens while all positions are scored in parallel.

### One headline can ask for one category

"Local team wins the final match" has one known category: Sports. The encoder
still returns six word rows of sixteen features, not a Sports score.
Average each feature column across the words to make one sixteen-number summary.
We average encoded features, not word IDs or category scores. This is a simple
summary choice, not something one-label prediction mathematically requires.

A learned classifier reads the summary and produces four raw scores: Sports,
Business, Science, World. Softmax turns them into category probabilities.
Cross-entropy then reads the probability assigned to the **known** category,
not whichever category currently scores highest, and gives one penalty.

The notebook's untrained model prefers Science at 37.60%, but the correct Sports
label receives 24.26%, giving a loss of 1.416. These are measured mechanics,
not evidence of a trained news classifier. PyTorch's cross-entropy takes the
raw scores and performs the softmax-based loss calculation internally; do not
feed it the displayed probabilities.

The category loss sends feedback through the classifier and the column averages
into the encoder and word table. No detach breaks this path. Backward computes
feedback, while an optimizer step must actually change the weights.
The average also loses separately addressable word rows, so it is not a
replacement for the source memory our writer needs.

### Read a source, then write a target

An encoder-decoder uses both ideas. The encoder reads the source with no mask and keeps
one note row per source word; it is not averaged, because the writer needs the detail.
The decoder writes like the decoder-only model, with one added sub-layer, cross-attention:
queries come from the words being written, and keys and values come from the encoder's notes.
The score table is `(writer words, source words)`, a rectangle whenever the two lengths differ (the notebook's toy has three of each, so it is square),
and each row of weights adds to 1. After the blend, the decoder's feed-forward network, scoring
head and next-word loss work as in the decoder-only case, now on the target.
The notebook's 4.3 builds this table in the open with one head; Section 8 builds the real decoder layer.

## 8. One loss trains the complete path

Cross-entropy loss becomes large when the model assigns little probability to the actual next token. Backpropagation follows every operation that contributed to those logits:

The notebook grades each of the six next-word questions separately, then averages
their penalties. Raising only `mat`'s score for the last question lowers that
question's penalty and leaves the other five unchanged. This is a hand-made control,
not training: it shows what the loss rewards before an optimizer changes anything.

```text
loss
-> vocabulary head
-> final normalization
-> FFNs
-> attention output and Q/K/V projections
-> token embeddings
```

The notebook verifies non-zero gradients at the embedding table, an attention query projection, an FFN expansion, and the output head after one backward pass. It also checks that the head's weights are unchanged: backward records feedback; an optimizer step must apply it.

Backpropagation is a training-time credit-assignment process. It is not another layer used during generation. The forward path predicts; the backward path computes how learned parameters should change.

### Make the writing challenge small enough to see learning

A novel has too many rare words and sentence patterns for a quick CPU demonstration.
Section 8 instead uses 320 original animal stories with deliberately repeated wording:
"The cat sat on the mat. It saw a red ball near the door." The animal, place, colour
and toy change. Whole combinations are held back before tokenizing; the wording remains
shared on purpose. The model still starts from scratch. T5 supplies a vocabulary, not weights.

In a measured run, 224 updates lowered held-back loss from 10.381 to 0.287 and raised
next-token accuracy from 0% to 87.1%. Scoring supplies the correct earlier target words,
so the notebook also checks free writing on three held-back beginnings. A continuation
included "the fox went back to the grass and fell asleep", but missed an opening word;
another switched animals. These are visible learned phrases, not proof of story understanding.

## 9. The starting numbers set the first moves

Before training, weights are just a grid of starting numbers. Two things go wrong if they are picked badly.

- **The twin problem (symmetry).** Hidden units with matching incoming and outgoing weights make the same calculation, receive the same feedback, and stay copies. Random starts break the tie. In a recorded 32-unit check, equal starts gave one feedback pattern and random starts gave 32. Different starts permit different learning; they do not guarantee useful specialization. Biases can start at zero once the weights differ.
- **The whisper-versus-shout problem (scale).** Think of a chain of amplifiers: a knob slightly too low fades the sound to silence by layer 24, slightly too high ends as static, and training needs the spread to stay about 1 forward and backward. A layer adds up one term per input (`fan_in` of them), like a noisy poll: 4 guesses total about ±2, 100 about ±10, 10,000 about ±100, growing like the square root of the crowd. So weights of size 1 inflate a wide layer's output by about `√width`. Scaling weights by about `1/√width` cancels that; dividing by the full width over-corrects. Too small and the signal and its feedback fade; too big and they grow or saturate. The same crowd math is why attention divides scores by `√d_k`.

Xavier balances `fan_in` and `fan_out` (spread `√(2 / (fan_in + fan_out))`); Kaiming scales up by `√2` (spread `√(2 / fan_in)`) because ReLU-like bends cut about half the signal; PyTorch's default is a deliberately cautious uniform draw within `±1/√fan_in`, built for blocks that normalization and shortcuts keep alive. Zero biases are safe once the weights differ. In a recorded 24-layer plain stack (width 64, GELU), a tiny start faded to about `1e-34`, a big one grew to about `1e10`, PyTorch's default faded to about `1e-13`, Xavier to about `1e-7`, and Kaiming stayed nearest 1. This is one run, not a training result.

Initialization is called once at the end of `__init__`, usually by `self.apply(self._init_weights)`, where the small function sets each `nn.Linear` weight (for example with `nn.init.xavier_uniform_`) and zeros its bias. The notebook's short example checks that the printed spread matches Xavier's prediction and that no two hidden units start identically.

Guardrails make the start less fragile: normalization, residual shortcuts, depth-scaled output projections for very deep stacks (named, not built), careful head and embedding scaling, and warmup. In the recorded 24-block check, forward values stayed usable, but input feedback ranged from about 0.15 to 370, so guardrails forgive a lot, not everything. One size still matters directly: the output head. An untrained model should start at chance, `ln(vocabulary size)`. PyTorch's default head starts about 0.13 to 0.17 above it, a head with tiny weights starts on it, and a head with spread-1 weights starts far above it.

When a run will not learn or hits `NaN` on step one, check activation spread and gradient size per layer on one batch before touching optimizer settings.

**Memory line: different starts break the twins, width-aware sizes keep the signal from whispering or shouting, and normalization forgives a lot but not the output head.**

## 10. Dropout makes practice harder on purpose

A model with millions of numbers learning from a small text can memorize it. Dropout makes training a little harder: on every training pass, each number in a chosen place is switched to zero with a small chance `p`, and the survivors are scaled up by `1 / (1 - p)`. The model cannot rely on any one number, so it spreads what it knows around.

Three places carry it in the notebook's encoder-decoder, all set by one `dropout` value:

- **The word rows**, before the first layer.
- **Each sub-layer's update**, before it is added to the row: `x + drop(sublayer(norm(x)))`. The row itself keeps flowing past.
- **The attention weights**, inside self-attention and cross-attention.

Dropout belongs to training only. `model.train()` turns it on and `model.eval()` turns it off, so scoring and writing must call `eval()`. `F.scaled_dot_product_attention` does not know about `eval()`, so the attention code passes `dropout_p` only while the module is training.

The notebook compares three settings on the repeated-pattern animal stories without
asserting that dropout must win. At epoch 16, no dropout reached held-back loss 0.350,
against 0.456 for dropout `0.1` and 0.446 for `0.2`. All three curves were best at
the last epoch, so this run has not demonstrated overfitting. Here, hiding signals
mostly slowed learning. This narrow check does not choose a dropout value for natural books.

**Memory line: dropout makes practice harder; whether that helps held-back writing is a question to measure.**

## 11. RoPE tells places apart by turning

A dot product sees what two vectors say, not where their words sat. Sections 1 to 6 of the notebook hand the toy blocks plain word rows and accept that; the encoder-decoder in Section 8 gets order from RoPE, which is torchtune's ready-made `RotaryPositionalEmbeddings`.

Cut a head's query or key into pairs of numbers. Each pair is an arrow on a flat page, and RoPE turns it by an angle that grows with the token's place. Pair `i` of a head of width `W` turns `10000 ** (-2i / W)` radians per token: a head of 16 has eight pairs, from about 1 radian per token down to about 0.0003, like second, minute and hour hands.

Two facts make this useful:

- **Turning keeps length.** Only direction changes, so a word's content is not stretched.
- **A score depends on the gap.** Query and key are each turned by their own place's angle, so the angle between them changes by the difference of the places. Gap 0 gives back the unturned score, and every pair of places with the same gap gets the same position effect.

Only queries and keys are turned; values are not. In cross-attention, source and target each count from 0, so the "gap" is not a real distance there.

[make_rope_figures.py](../scripts/make_rope_figures.py) runs the real torchtune part on a 16-number head and draws both facts: how a fast and a slow pair turn, and a six-place score grid whose diagonals each hold one number. It also asserts the facts each time it draws. The demo repeats one query and one key at every place so that place is the only change; it is not a trained model.

**Memory line: RoPE does not add a place label to a word. It turns query and key, so that scores carry the gap.**

## 12. Model families reuse the block differently

| Family | What it does | Attention rule | Why it fits |
|---|---|---|---|
| Encoder-only | Builds contextual input representations | Every valid input position can read every other | Classification, extraction, tagging, retrieval |
| Decoder-only | Extends one growing sequence | Every position reads only its visible prefix | Completion, chat, code generation |
| Encoder-decoder | Reads one sequence and writes another | Bidirectional source memory plus causal target and cross-attention | Translation, summarization, structured transformation |

The block components are shared. Masks and the source/target boundary change how information is allowed to move.

### Blank slots must not count as words

Padding makes a batch rectangular, not longer in meaning. Attention must ignore padded keys,
word-prediction loss must skip padded answers, and any average over words must exclude padded rows:
six real rows plus three zero rows divide by nine, shrinking the summary to two-thirds. Ignore padding by
the mask, not by testing for zeros, since padded rows do not stay zero after learned layers.

## 13. Practical failure modes

- **Confusing sentences with positions:** keep batch items separate when rearranging word and head axes.
- **Averaging padding into a sentence summary:** select real token rows, even if padding happens to be zero.
- **Leaving dropout on while scoring or writing:** the model flips coins and gives different answers to the same input. Call `model.eval()`.
- **Forgetting that `scaled_dot_product_attention` ignores `eval()`:** pass `dropout_p` only when training.
- **Starting every weight at the same value:** hidden units stay copies of each other and learning cannot tell them apart.
- **Copying a plain-stack start into a real block, or the reverse:** PyTorch's default fades in plain deep stacks but suits pre-norm blocks.
- **Starting the output head with large weights:** the model begins confidently wrong and the loss starts far above `ln(vocabulary size)`.
- **Expecting one set of weights to be two different lookups at once:** independent heads provide separate routing capacity.
- **Assuming heads must be interpretable:** inspect behavior, but do not turn a heatmap into a causal explanation.
- **Removing the FFN:** attention can route information but loses private nonlinear processing.
- **Changing model width inside a sublayer:** residual addition requires matching outer shapes.
- **Normalizing across token positions:** LayerNorm should operate across each token's features.
- **Removing residual paths in deep stacks:** information and gradients must traverse every transformation.
- **Applying softmax before cross-entropy:** pass raw logits to the loss.
- **Calling backpropagation part of inference:** generation uses the forward path unless gradients are explicitly requested.

The durable model is: **multi-head attention gathers several views, the FFN transforms each token privately, normalization conditions each sublayer, residuals preserve continuity, the vocabulary head predicts, and one loss sends responsibility through the whole learned path.**
