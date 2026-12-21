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
This block uses the additive-position inputs from setup, not RoPE, to keep the code focused.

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

The notebook shifts one token by `+8` and multiplies another by `5`. Before LayerNorm their scales disagree; afterward every token has feature mean near zero and standard deviation near one. LayerNorm conditions the next computation. It does not create context.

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
positioned embeddings
-> block 1
-> block 2
-> ...
-> final contextual vectors
```

A later layer can operate on relationships discovered by earlier layers. Sequence length and model width still remain fixed through the stack.

The final vectors are not tokens or probabilities. They are contextual feature representations waiting for a task-specific output head.

### A ready-made block keeps the same boundary

PyTorch's ready-made encoder layer packages the same attention, private processor,
normalization and residual additions. It is not another attention step after our block.
We give it already positioned rows and choose pre-normalization to match our ordering.

The batch axis is a wall between sentences: words inside one sentence may exchange clues,
but separate sentences may not. In the notebook, the first sentence gives the same output,
up to rounding, whether it runs alone or beside a numerically changed second input.
The explicit batch-first layout tells the ready-made layer where that wall belongs.
Matching shape and ordering does not mean independently initialized blocks give identical numbers.

## 7. The vocabulary head produces logits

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

### One sentence can ask for one answer

For "the cat sat on the mat", writing asks for a next-word score list at each position.
Classification might ask only whether the whole sentence is about a cat.
The block still returns one contextual row per word; the output head changes.

The simplest sentence head averages the word rows, keeping one average for each feature.
Six rows of sixteen numbers become one row of sixteen, then a small learned head makes
two label scores. Averaging the features instead would leave one number per word:
the wrong summary for this job.

Those scores are untrained logits, not evidence of cat recognition. The notebook measures
the readout's shape, not its accuracy. Averaging also loses the individual rows; it is not
a replacement for the detailed source memory our writer needs.

## 8. One loss trains the complete path

Cross-entropy loss becomes large when the model assigns little probability to the actual next token. Backpropagation follows every operation that contributed to those logits:

```text
loss
-> vocabulary head
-> final normalization
-> FFNs
-> attention output and Q/K/V projections
-> token embeddings
```

The notebook verifies non-zero gradients at the embedding table, an attention query projection, an FFN expansion, and the output head after one backward pass.

Backpropagation is a training-time credit-assignment process. It is not another layer used during generation. The forward path predicts; the backward path computes how learned parameters should change.

## 9. The starting numbers set the first moves

Every weight starts as a random number, and training nudges it. Two choices hide in "random".

- **Random, not equal.** If every weight in the FFN starts at the same value, all 32 hidden units get the same gradient and stay copies of each other. In the notebook, one start gave 1 distinct gradient row out of 32, and a random start gave 32.
- **The size.** A layer scales the spread of its numbers by about `w × √width`. Below 1 the numbers fade layer by layer, and above 1 they blow up. Xavier aims at a factor of 1 for bends that keep the signal, and Kaiming adds a little extra because ReLU and GELU cut about half of it. In 24 plain layers, a tiny start faded to about `1e-34`, a big one grew to about `1e10`, PyTorch's default faded to about `1e-13`, and Kaiming stayed nearest 1.

Real blocks are more forgiving. LayerNorm and residual paths kept the stream between about 1 and 30 for every start, though the learning signal at the input still ranged from about 0.15 to 370. One size still matters directly: the output head. An untrained model should start at chance, `ln(vocabulary size)`. PyTorch's default head starts about 0.13 to 0.17 above it, a head with tiny weights starts on it, and a head with spread-1 weights starts far above it.

**Memory line: random breaks the tie, size sets the first moves, and normalization forgives a lot but not the output head.**

## 10. Dropout makes practice harder on purpose

A model with millions of numbers learning from a small text can memorize it. Dropout makes training a little harder: on every training pass, each number in a chosen place is switched to zero with a small chance `p`, and the survivors are scaled up by `1 / (1 - p)`. The model cannot rely on any one number, so it spreads what it knows around.

Three places carry it in the notebook's encoder-decoder, all set by one `dropout` value:

- **The word rows**, before the first layer.
- **Each sub-layer's update**, before it is added to the row: `x + drop(sublayer(norm(x)))`. The row itself keeps flowing past.
- **The attention weights**, inside self-attention and cross-attention.

Dropout belongs to training only. `model.train()` turns it on and `model.eval()` turns it off, so scoring and writing must call `eval()`. `F.scaled_dot_product_attention` does not know about `eval()`, so the attention code passes `dropout_p` only while the module is training.

In the notebook, with no dropout the held-back loss bottomed out at epoch 10 (about 5.56) and climbed to about 6.41 by epoch 16. With dropout `0.1` it reached about 5.34 and was back to only 5.37 at epoch 16. Dropout did not make learning faster. It made memorizing slower.

**Memory line: dropout is a training-only rule, and its payoff is time before overfitting, not speed.**

## 11. Model families reuse the block differently

| Family | What it does | Attention rule | Why it fits |
|---|---|---|---|
| Encoder-only | Builds contextual input representations | Every valid input position can read every other | Classification, extraction, tagging, retrieval |
| Decoder-only | Extends one growing sequence | Every position reads only its visible prefix | Completion, chat, code generation |
| Encoder-decoder | Reads one sequence and writes another | Bidirectional source memory plus causal target and cross-attention | Translation, summarization, structured transformation |

The block components are shared. Masks and the source/target boundary change how information is allowed to move.

### Blank slots must not count as words

Padding makes a batch rectangular, not longer in meaning. Averaging six real rows and
three zero rows divides by nine, shrinking the summary to two-thirds of its original value.
The notebook recovers the original summary by selecting only real rows before averaging.
Changing the padded numbers to `100` still leaves that summary unchanged.

This is a pooling check with padding added after the block, not an attention-masking test.
Attention must separately ignore padded keys, word-prediction loss must skip padded answers,
and a sentence summary must exclude padded rows. An all-padding sentence has no summary;
the helper reports an error rather than silently inventing one.

## 12. Practical failure modes

- **Confusing sentences with positions:** explicitly match the ready-made layer's batch layout to the input.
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
