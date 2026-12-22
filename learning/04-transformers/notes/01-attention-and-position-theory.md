# Attention, Position, and RoPE: Handwritten Theory Notes

**Resuming Stage 03's complaint:** averaging embedding rows forgets order. `the cat sat on the mat` and `the mat sat on the cat` use the same six rows, so their average is identical ([03A's final complaint](../../03-language-model-foundations/03-language-models/03A-training-skeleton-and-word-objectives.ipynb#a-final-complaint-the-average-forgets-who-did-what)). Tokens, IDs, and embedding rows are taught in Stage 03's [tokenization and embeddings theory](../../03-language-model-foundations/02-tokenization-and-embeddings/02A-tokenization.ipynb). This Part keeps one row per position and lets the rows talk to each other.

## 1. Attention lets token positions communicate

Token embeddings begin as separate rows. The vector for `cat` does not yet contain anything from `sat` or `mat`. Attention gives every token position a direct way to retrieve information from other positions.

The smallest attention operation has three steps:

```text
compare the current query with every key
-> normalize the scores into routing weights
-> use those weights to blend the values
```

The result is one contextual vector per query position. Unlike a single pooled sentence vector, attention preserves a separate output row for every token.

Softmax makes routing weights positive and makes each row sum to one. Attention is therefore a soft lookup: a query can retrieve a mixture instead of selecting exactly one value.

## 2. Q, K, and V separate three roles

In `the cat sat on the mat`, imagine `sat` looking for who might be sitting. Comparing
`sat`'s entire row with every other entire row finds similarity to an action, but the useful
clue might be a living thing. What a word is like and what it needs to find are different jobs.

Give each token three views of its current row:

- **Query:** what information am I looking for?
- **Key:** what kind of information do I advertise?
- **Value:** what information do I deliver if selected?

A query-key match controls where attention looks. The value carries what gets delivered. Think
of a drawer label and its contents: the label helps you decide which drawer to open; it does not
have to contain everything inside. The same three conversions are applied to every position; in
a trained model their weights are learned.

In the notebook's hand-set example, `sat` compares with each word's *alive* slider. `cat`
receives about 0.264 of the weight, while `mat` receives about 0.164. Keeping that route fixed
while changing the value view changes the information received. These hand-picked numbers show
the flexibility of separate roles; they do not show learned sentence understanding. Plain
attention can also use the original rows directly.

The operation order is:

```text
token vectors
-> Q, K, V projections
-> compare every Q with every K
-> scale and mask scores
-> softmax
-> weighted mixture of V
```

Attention weights are routing coefficients. They are not a complete explanation of a model's decision because values, later layers, residual paths, and FFNs also affect the result.

## 3. Plain attention is blind to order

Content-only self-attention is permutation equivariant. If `the cat sat on the mat` is reversed to `mat the on sat cat the`, the same content comparisons occur in reversed coordinates and the output rows reverse to match. Nothing inside pure attention says which row came first.

This is useful as a consistency property, but fatal when order changes meaning:

```text
the cat sat on the mat
the mat sat on the cat
```

Nothing in a content-only query-key comparison says which row came first or how far apart two rows are. Attention solves communication, not position.

## 4. Additive position is the baseline fix

### The obvious idea, and why it fails

The first idea is to count: add 0, 1, 2, 3 ... to every number in a word's row. Three things go wrong. **The counter drowns the word:** word numbers live between about -1 and +1, so at position 5,000 `cat`'s row `[0.95, 0.75, 0.15, 0.10]` becomes `[5000.95, 5000.75, 5000.15, 5000.10]`, and numbers that large make training unstable. **Unseen lengths break it:** a model trained on 500 words has never met a counter of 800 (a table of learned position rows has the same limit). **The score reflects where, not how far:** the notebook scores `cat` then `sat`, one step apart, as 14.50 at positions 1, 2 and 4,016,014.50 at positions 1001, 1002. Nothing says the step from 1 to 2 equals the step from 1001 to 1002.

### Waves, clock hands, and the gap

A wave stays between -1 and +1 forever, so position 10,000 is no bigger than position 1. Give each position the sine and cosine of an angle that grows with position and the position signal never drowns the word and never leaves the range the model has seen. One wave repeats (the fastest pair here comes back after about 6 positions), so use several, like the hands of a clock: fast hands separate neighbours, slow hands separate places far apart. The slowest of eight hands repeats only after about 20,000 positions, so every position in a realistic document gets its own signature.

The second gift is the gap. For one hand at angles `a` and `b`, `cos(a) * cos(b) + sin(a) * sin(b) = cos(a - b)`: multiplying two position rows and adding leaves only the **difference** of positions. In the notebook, positions (2, 3) and (1002, 1003) both score 7.4852, and (2, 7) and (1002, 1007) both score 6.1370, while a gap of 48 scores 2.5112. A counter cannot do this.

### Adding the pattern to the words

The original Transformer adds a fixed position pattern to each token vector before attention. Imagine several clock hands moving at different speeds. Their combined angles provide a distinct signature at every position.

The two occurrences of `the` retrieve the same base embedding row, but receive different position patterns. They therefore enter the attention projections as different vectors.

Additive position is a valid and effective design. It makes absolute position available to the model, and learned projections can use that signal to learn relative relationships.

Then comes the nagging question: the clean pattern is added to content **before** learned Q/K projections. The notebook compares pure position with `content + position` after one random query projection. The distance-readability correlation falls from about `0.83` to `0.50`.

That does not prove additive position fails. It proves that relative distance is learnable but not guaranteed to remain explicit in the score geometry. The complaint is now precise: put position where attention actually compares tokens.

Before the dials, think of `cat` asking for context. Its query is a learned question; another position's key is the label it can match; that position's value is what it delivers. The real path is `states -> Q/K/V projections -> head split -> rotate Q and K -> scaled scores -> masks -> softmax -> weighted values`. Projections make those three learned views. Heads are smaller parallel lookup lanes. Scaling controls score size; masks block illegal routes; softmax makes weights that sum to one. Values are not rotated. The notebook's Section 3 is a visual preview of the turning, not a claim that rotation happens before projection. Sections 4–5 connect the picture to the learned questions, labels, values, and score calculation.

## 5. RoPE puts position inside the comparison

RoPE acts after queries and keys are projected and split into heads. It treats each adjacent feature pair as a tiny two-dimensional dial.

A pair is two neighbouring numbers inside one vector: inside one query, or inside one key, never one from each. In the notebook's crude first version, `cat`'s key is its embedding row `[0.95, 0.75, 0.15, 0.10]`, so pair 0 is `(0.95, 0.75)` and pair 1 is `(0.15, 0.10)`. One number cannot turn; it can only grow, shrink, or flip sign. Two numbers make an arrow on a flat plane, and an arrow can turn without changing length. Query pair 0 meets key pair 0 only later, when the score is computed.

```text
position 0 -> no turn
position 1 -> one step at this pair's speed
position 5 -> five steps at this pair's speed
```

Different pairs turn at different speeds. Fast pairs distinguish local changes; slow pairs preserve broader position patterns.

The visual is built in public:

```text
one dial
-> complaint: a vector has several pairs
-> stacked dials across positions
-> complaint: snapshots hide motion
-> animation
-> complaint: unit arrows hide what happens to real numbers
-> cat's actual key, turned position by position
```

The failed attempts matter because they reveal what the final picture must explain.

Two properties matter:

1. **Rotation preserves vector length.** It changes an arrow's direction, not its magnitude.
2. **The query-key comparison exposes relative gap.** Move both tokens together and their absolute turns change, but their relative alignment stays the same.

For example, query/key positions `(2, 7)` and `(5, 10)` both have gap five. The notebook verifies that their selected rotated dot products match.

RoPE rotates Q and K because they determine where attention looks. It does not rotate V because V carries the content being retrieved.

RoPE does not guarantee that farther tokens always receive lower scores. Its multi-speed rotations make relative gaps distinguishable; token content and learned projections still determine whether a distant token matters.

## 6. RoPE and cached generation

During autoregressive generation, a token's key is rotated for its position before entering the KV cache. Future tokens reuse that stored rotated key. Only the new token's query and key need new rotations.

This avoids re-rotating the old prefix, but RoPE is not literally free. It adds small elementwise work, cached keys and values still consume memory, and causal masking remains necessary during training and batched attention.

The cache stores layer-specific keys and values, not final predictions. RoPE changes the key geometry stored in that cache; it does not remove the cache itself.

## 7. Why score scaling matters

Softmax reacts to how far apart scores are. Take `cat`'s scores from the notebook and stretch them 8 times further apart: the order stays the same, but `cat`'s attention to itself jumps from 0.354 to 0.968 and `mat` falls from 0.230 to 0.031. Attention becomes all-or-nothing for no reason except the size of the numbers.

That hurts twice. Attention looks sure of itself before it has learned anything. And learning gets stuck: like a dimmer switch pushed against its end-stop, a weight near 0 or 1 barely moves when its score is nudged. The notebook measures this "room to move" as `p × (1 - p)` added up over the weights; stretching dropped it from 0.777 to 0.061.

What stretches scores in a real model is width. A score adds up one product per number, and adding more numbers is like adding more coin flips: the total wanders further from zero, but only like the square root of the count, because ups and downs partly cancel. Random scores measured about 2, 4, 8 and 16 for widths 4, 16, 64 and 256.

So the fix is to divide every score by the square root of the width:

`attention = softmax(QK^T / sqrt(head_width)) V`

Dividing by the full width would shrink too much: every key drifts towards the same weight, and attention turns back into the plain average that could not tell who sat on whom. With 12 random keys, the top weight went from 0.471 to 0.930 with no scaling, stayed between 0.277 and 0.293 with square-root scaling, and slid from 0.168 to 0.092 when dividing by the width. Only the square root keeps attention behaving the same at every width. Scaling protects the learning signal; it is not cosmetic.

## 8. One lookup has one set of mixing instructions

### Many feature comparisons become one score

Compare `sat`'s eight-number query with `cat`'s eight-number key. Multiply
matching entries, then add all eight products: `0.72 + 0.20 + 0.72 + 0.02 +
0.02 + 0.03 + 0.00 + 0.56 = 2.27`. Eight comparisons produced one scalar score.
Dividing by `sqrt(8)` gives about `0.803`.

Repeating that dot product for six queries and six keys gives a `6 x 6` grid.
The feature axis is summed over in the score calculation, not deleted from
the token states or the value vectors.

### One scalar weight scales a whole value vector

`0.803` is a scaled score, not an 80.3% probability. Softmax compares all six
scores in the asking token's row. In the notebook's hand-set example,
`cat` receives a weight of about `0.233`.

That one weight scales every entry of `cat`'s V vector. A source cannot use
weight `0.80` in one output coordinate and `0.10` in another inside the
same head. Scale each source's V vector, then add matching entries.
The result is still a vector; the limitation is its shared source mixture.

Other asking words get their own recipes. Inside one lookup, though, **all features
share the same source proportions**. Could different parts of the result use different
recipes instead?

Think of one linked mixing dial: turning up the vocals also changes the bass.
You cannot set them independently. Separate heads give separate slices their own dials.

### Separate heads give separate slices their own recipes

To see the trade-off, shrink the example to two sources and two made-up V readings:

| Source | Person clue | Place clue |
|---|---:|---:|
| cat | 8 | 2 |
| mat | 2 | 8 |

Half from each source gives `5.0` for both clues. Change the lookup to take about 90% from
`cat`: the person clue rises to about `7.4`, but the place clue drops to about `2.6`.
One knob moved both clues.

Give different parts of `sat`'s joined row different recipes. Lookup A scales each
source's whole V vector by A's weight, then adds the weighted vectors entry by entry.
Lookup B does the same with B's weights. Each lookup is an **attention head**.

With mostly `cat`, A receives roughly `[7.2, 1.8]` from `cat` and `[0.2, 0.8]`
from `mat`. Adding corresponding entries gives **`[7.4, 2.6]`**, which fills the
first two slots. B favors `mat`: `[0.8, 0.2]` plus `[1.8, 7.2]` gives
**`[2.6, 7.4]`**, which fills the next two slots.

The joined row is **`[7.4, 2.6 | 2.6, 7.4]`**. Both complete slices remain;
we did not choose only their strong entries or average the two heads.
Different weights across source tokens produced different information in
different slices of the current token's intermediate representation.

Inside each slice, a source's one weight scales all entries together.
Across slices, those weights can differ. Changing only B's recipe changes only
the last two slots before output mixing; A's first two slots stay unchanged.

Each head starts from the **whole incoming row** and learns smaller Q/K/V views.
We split the converted rows, not raw input slots reserved for particular meanings.
Join the result slices side by side, then use a learned output conversion to mix
the joined row. Together, this is **multi-head attention**.
The head boundaries identify the joined row **before** that output conversion.
Afterwards, a final entry can mix information from several heads.

The notebook's clean animation reveals scaled source vectors, slot-by-slot sums,
and their joined slices in fixed text rows, using recorded numbers.
Its second animation visits all six asking positions: every head can use all six
sources and returns four numbers per position. Two such slices restore an 8-number
row. More heads at fixed total width means smaller views.

The semantic clue example is hand-picked, and the full-sequence projections are
untrained. Neither establishes learned "who" or "where" roles, or proves that more
heads always improve a model. A single head has learned values and later processing too.
Multiple heads provide independent routing within one layer, not merely parallel
hardware execution and not a universal proof that every task needs more heads.

Part 2 implements the output mix and puts the gathering step inside a complete block.
Once each word has its clues, how should it use them, and what should it keep from before?

## 9. Masks change which routes are legal

An encoder may let every query read every valid input key. A decoder applies a causal mask so position `i` can read only itself and earlier positions. Padding masks block empty batch positions.

Mask scores before softmax. A blocked score should receive zero routing probability, not merely a small value.

RoPE and masking solve different problems:

- RoPE makes position gaps visible in query-key geometry.
- A mask enforces which token pairs are allowed to communicate.

## 10. Practical failure modes

- **Calling attention order-aware by itself:** prove the shuffle-equivariance failure first.
- **Rotating values:** values carry retrieved content; rotate Q and K.
- **Applying RoPE before head splitting:** feature pairs can cross the wrong head boundary.
- **Assuming distance means decay:** relative gaps are available, not monotonically penalized.
- **Skipping score scaling:** wide heads can saturate softmax.
- **Masking after softmax:** illegal routes may retain probability.
- **Reading one heatmap as reasoning:** attention is one routing stage in a larger computation.
- **Running attention and then multi-head attention as separate stages:** the original lookup is the operation inside each head.
- **Treating head slices as permanent semantic slots:** the learned output conversion can mix across head boundaries.

The durable model is: **Q asks, K advertises, V delivers; position makes order visible; RoPE turns Q/K pairs so comparisons expose relative gaps; scaling and masks keep lookups usable; multiple heads let those same lookups use different source weights at once.**
