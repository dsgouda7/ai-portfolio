# One Growing Page: The Decoder-Only Model, Handwritten Theory Notes

**Plain-English starting point:** Part 2's writer had a separate reader. Take the reader away and the writer is left with one page: the words so far. It is graded on the next word of that same page, so the answer is sitting in its own input. Everything in this chapter is about keeping the model honest about that.

## Starting point: guess the next word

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


### One loss trains the complete path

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


## 1. Take the reader away

A Part 2 decoder layer had three steps: look back at the words written so far, look at the reader's notes about a source, then think about each word on its own. With nothing separate to read, the middle step has nothing to do. A decoder-only layer keeps two steps: causal self-attention, then the feed-forward network.

```text
Part 2 decoder layer:   look back -> read the source -> think
decoder-only layer:     look back                    -> think
```

The attention and feed-forward code are Part 2's, unchanged. The model got smaller, not bigger.

**Memory line: no reader, no cross-attention. The page is its own source.**

## 2. One sentence, many lessons

Training needs a question with a known answer. Show the words so far; the word that really came next is the answer.

```text
<BOS>                           -> the
<BOS> the                       -> cat
<BOS> the cat sat on the mat    -> <EOS>
```

Eight tokens give seven lessons, and nobody labels anything. In code the inputs and the answers are one list cut one step apart.

Some lessons are coin flips. After `the` the next word is `cat` or `dog`, and nothing on the page says which. So even a perfect, honest model keeps some loss. We can compute how much: for every exact beginning, count what followed, guess in those proportions, and average the surprise. In the notebook's sentences that **floor** is about 0.43. A guesser that knows nothing about 13 word pieces scores about 2.57.

**Memory line: the floor is the best an honest guesser can do. It is a ruler for the loss.**

## 3. The model can cheat

Here is the complaint. The answer for the position of `cat` is `sat`, and `sat` is on the page one place to the right. With ordinary attention the state at `cat` can read it. That is copying, not predicting.

The fix is the **causal rule**: each position may look at itself and earlier positions, never later ones. Two measurements show it matters:

- **A structural test.** Change only the last word of the sentence. With the rule on, the scores at every earlier position move by exactly 0. With it off, they move.
- **A training test.** Train two models from the same weights on the same batches. With the rule on, the loss settles at about 0.44, right on the floor. With it off, it falls to about 0.002, more than a hundred times below a floor no honest guesser can beat.

Both models trained happily and both printed a loss. Only the floor told them apart.

**Memory line: a loss below the floor is not learning. It is copying.**

## 4. Batches and padding

Sentences differ in length, so a batch is padded with `<PAD>` on the right and padded answers are skipped by the loss. Do the pads leak into real words? Not here. Pads sit to the right of every real word, and the causal rule never lets a word look right, so no real word can see one. Scoring a short sentence alone and padded inside a batch gave identical scores. A reader that looks both ways, or padding on the left, would need a padding mask.

Three protections do different jobs: causal visibility hides later key positions,
a padded-key mask hides placeholder keys, and an ignored loss target removes a
prediction from grading. Ignoring an answer does not hide that input from attention.
Right-padding lets the causal rule do the key-hiding job in this specific model;
it does not make padded-key masks unnecessary in every layout.

## 5. Writing is one word at a time

Training scores every position at once, because the whole page is known. Writing cannot: the next input depends on the last choice.

```text
page so far -> scores for the next word -> pick one -> add it -> repeat
```

The loop stops when the model writes `<EOS>` or when a length limit is reached. Picking is a separate choice from learning:

| Pick | What it does |
|---|---|
| Greedy | always the highest score |
| Sampling | turn scores into chances and draw |
| Temperature | divide the scores first: below 1 sharpens, above 1 flattens |
| Top-k | draw only from the k best |

Greedy writing from `the` gave `the cat sat on the mat`. After `the cat`, counting says `sat` half the time. The model said about 0.55 at temperature 1, 0.73 at temperature 0.5, and 0.39 at temperature 2.

**Memory line: the model learns the chances. Temperature and top-k only change how boldly we pick.**

## 6. The cost of one word at a time

Every pass hands the model the whole page, and the earlier rows were already worked out the pass before. Writing 6 tokens processed 27 positions when only 7 needed work. The cure is to keep each layer's keys and values for earlier words, a KV cache, built in Part 6.

## What can go wrong

| Symptom | Likely cause |
|---|---|
| Loss far below what the data allows | The model can see the answer: causal rule off, or a mask that leaks |
| The model learns to say `<PAD>` | Padded answers were graded |
| Padded batches change a real word's scores | The reader looks right, or padding sits on the left, and there is no padding mask |
| Output repeats itself | Greedy or too-cold sampling |
| Output turns to nonsense | Sampling too hot, or no top-k |
| The floor looks like a pass mark | It was counted on the training sentences; real text needs held-back loss |

**One sentence to keep:** A decoder-only model learns by guessing the next word of its own page, so its whole design rests on one rule: no position may look at anything to its right.
