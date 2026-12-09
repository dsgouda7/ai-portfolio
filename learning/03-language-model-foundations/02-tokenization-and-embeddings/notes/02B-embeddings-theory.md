# Embeddings: Handwritten Theory

Read alongside [02B - Embeddings](../02B-embeddings.ipynb), after
[02A - Tokenization](../02A-tokenization.ipynb) and its [notes](02A-tokenization-theory.md).

**Carry-in:** every piece now has a stable ID. An ID is an address, not a measurement.
What does it fetch, and how do those numbers become useful?

Keep two named examples apart. The **lookup table** (`the`, `cat`, `sat`) uses
hand-picked rows to show what lookup does. The **learning game**,
**cat/dog -> sat/slept; bird -> flew/sang**, trains a fresh random table and a separate
predictor on six supplied cards. IDs stay fixed throughout; stored weights change.

## 1. An ID is a name; an embedding is the readings

Picture a catalogue of objects found by space probes: `Earth`, `Object-417`,
`Object-892`. Names tell you which record you have, not which object is
Earth-like. Give every object the same readings (size, temperature, air) and
the question becomes easy: Object-417's readings sit close to Earth's
(distance 0.05 after scaling each channel), Object-892's do not (1.74).

A token's ID is the name; its embedding is the readings: a short row of numbers
that should describe how the word behaves, so that words used alike, such as
`cat` and `dog`, end up with similar rows pointing in a similar direction.
Nobody hands us sensors for words: the numbers start arbitrary and training must
discover useful ones. They need not have human-readable meanings. In code, one
matrix row stores one word's readings. Lookup retrieves it; it does not measure
the sentence afresh.

The notebook first uses this exact miniature table:

| Word | Local ID | Stored row |
|---|---:|---|
| the | 0 | [2, 0] |
| cat | 1 | [1, 3] |
| sat | 2 | [0, 4] |

ID 2 fetches the `sat` row, not twice some other row. ID zero fetches `[2, 0]`,
not zeros.

These are hand-picked teaching numbers, not learned features. The table has
three words and two numbers per word. It reappears in 03A so that only the
new operation, combining rows, needs your attention.

**Complaint:** why not send one box per word instead?

## 2. A compact row replaces a giant checklist

A **one-hot** row has one box per vocabulary item: one is selected, the rest
are zero. Multiply that checklist by the embedding table and it selects the
same row as direct lookup. The notebook checks that equality on `cat`: both give `[1, 3]`.

Every distinct pair of one-hot rows is equally far apart (1.41 in the notebook). The
checklist distinguishes identities but says nothing about related uses.

An embedding can give each selected token a much shorter row. A 50,000-word
vocabulary might use 32 numbers per selected row instead of 50,000 checklist
entries. The shared table still has 50,000 rows. Lookup avoids constructing
the giant checklist; it doesn't make the table disappear.

That is the first embedding job: compact features. The second needs learning.

## 3. The embedding is the row, not the guess

Follow `cat` through two steps. Lookup turns ID 1 into its row `[1, 3]`: that row is
`cat`'s **embedding**. A separate prediction layer then turns the row into one score per
possible answer. It is just another small table of weights: each answer adds up
*reading x weight*, giving `[3, 1, 4]` for `the`, `cat` and `sat`.

Both tables here were picked by hand, so `sat` wins only because of our choices. In a real
model both start random and training adjusts both; the IDs never change. To keep a word's
embedding, take its row from the table, not the scores.

**Complaint:** what practice could give two different word rows something useful
in common?

## 4. Give the rows a reason to change

The notebook supplies six questions: `cat` and `dog` each support `sat` and
`slept`; `bird` supports `flew` and `sang`.

This is a controlled learning game, not a claim that birds can never sleep.
The questions are hand-picked, not extracted from the six notes.

One trainable table fetches four-number input rows. A separate prediction
layer turns each row into scores for all seven vocabulary words.
Both belong to the model, so both receive feedback and can change.
The integer input is only an address. The fetched row is an input to the
prediction layer, but a trainable weight of the whole model. Its random numbers
are drawn once at setup, then reused and updated, not redrawn for each word.

After 250 updates, the recorded loss falls from about **2.0201 to 0.6932**.
The cat/dog row distance changes from about **3.2438 to 3.0296**, which
sounds like almost nothing happened.

Distance mixes two things: which way a row points and how long it is. Measure
direction alone (cosine similarity) and the picture changes: cat/dog goes from
**-0.056 to +0.684**, while cat/bird goes from **+0.394 to -0.054**. Nobody said
cats and dogs are alike; sharing the answers `sat` and `slept` pushed their rows
the same way. The `sat` and `slept` rows don't move at all: they were only ever
answers, and a row only learns when its word is looked up.

The loss shows better practice answers. Direction shows which rows the job
treated alike, not a complete measurement of meaning.

After training, the notebook fetches the four-number cat row directly from
the embedding table, then separately prints its seven prediction scores.
The trained row is the embedding to keep, not the score list. Discarding the
head doesn't erase what the table learned, but using it on a new job still
needs evidence.

Shared use can teach shared features, but it doesn't require identical rows.
A predictor can also learn around fixed random rows. Transfer to different
examples needs a separate test.

**Complaint:** why doesn't this easy task drive the loss all the way to zero?

## 5. The cat has two legitimate answers

The identical `cat` input appears with two different answers. With no extra
clue, a deterministic forward pass cannot identify which card we drew.

Softmax turns raw scores into chances that add to one. The trained cat and
dog shortlists each give roughly half to `sat` and half to `slept`.
This is sensible uncertainty, not necessarily failed training.

Choosing the biggest chance repeats the same answer. Sampling uses the whole
spread: the recorded twelve cat draws include both `sat` and `slept`.
The distribution stays fixed while the draws vary.

The random draw is a separate decision from embedding lookup. Neither shorter
rows nor similar rows automatically makes prediction nondeterministic.

**Complaint:** if the answer says `sat`, which input row actually receives feedback?

## 6. Follow one question through a fresh model

The gradient probe creates another random model and asks only `cat -> sat`.
Only the cat input embedding row receives a gradient. The target is checked
against output scores; it is not another input lookup.

Then a fresh plain SGD step changes the cat row and the predictor weights.
Input and answer IDs remain exactly the same. A second lookup at the same
address fetches the updated cat row. That is learning features, not editing data.
With no momentum or weight decay in this probe, unused input rows stay unchanged;
other optimizer settings can move them for those separate reasons.

The prediction layer also receives gradients. Saying that only one embedding
row participates does not mean only one row of every weight table changes.

Fresh state matters here. Gradients from the earlier full training run would
make it harder to isolate this one question.

**Complaint:** one row per word still can't tell which meaning a sentence intends.

## 7. One stored row, two meanings

The `bark` in **the loud bark woke the cat** and in
**the rough bark covered the tree** starts from the same stored row.
Lookup sees an identity, not the sentence.

Adding different neighbours changes the result in the notebook's small demonstration.
That mixing rule is hand-written, not trained understanding. Later models
learn how surrounding words should affect each occurrence.

Similar usage also isn't synonymy: `happy` and `sad` fit similar sentence slots
while meaning opposite things. Nearby rows are clues, not replacement rules.

**Complaint:** batching adds positions that aren't words at all.

## 8. Blank seats must not count as evidence

Unequal notes need padding to fit in one rectangle. A mask marks real seats.
The notebook's invented losses average to **0.175** when blanks count and
**0.300** when only real targets count. Excluding blanks changes both the sum
and the number of graded targets.

Keep three jobs apart: an input padding mask excludes blank evidence; a loss
mask excludes blank answers; a causal mask blocks future clues. An embedding's
padding-row setting is another input-side control, not a substitute for loss masking.

In PyTorch, flatten example and position together, leaving each vocabulary score
row beside its matching target. Flattening changes the layout, not the
question/answer pairing.

The explicit real-target average matches `ignore_index`: both measure about
**2.3513** in this probe. Appending extra pad columns leaves that correct
answer unchanged.

Separately, an embedding's padding-row setting prevents lookup gradients for
that input row. It doesn't remove padded output targets from loss.

Watch for mixed ID maps, raw scores called probabilities, accidental gradient
accumulation, and sampling mistaken for training.

**Next complaint:** we supplied every practice pair. [03A's notebook](../../03-language-models/03A-training-skeleton-and-word-objectives.ipynb)
will turn ordinary stories into different questions for CBOW, Skip-gram, and a
reader/writer, each with its own data preparation.

**Remember:** lookup fetches features, practice changes them, the predictor
scores answers, and sampling draws from the chances.
