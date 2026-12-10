# Embeddings: Handwritten Theory

Read alongside [02B - Embeddings](../02B-embeddings.ipynb), after
[02A - Tokenization](../02A-tokenization.ipynb) and its [notes](02A-tokenization-theory.md).

**Carry-in:** every piece now has a stable ID. An ID is an address, not a measurement.
What does it fetch, and how do those numbers become useful?

Keep two named examples apart. The **readings table** (`cat`, `dog`, `sat`) uses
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

The notebook first uses a hand-picked table with two pretend readings,
"how animal-like" and "how much an action":

| Word | ID | Readings |
|---|---:|---|
| cat | 0 | [0.9, 0.1] |
| dog | 1 | [0.8, 0.2] |
| sat | 2 | [0.1, 0.9] |

Looking up `cat` means going to row 0 and copying `[0.9, 0.1]`; the ID only says
where to look. `cat` is 0.14 from `dog` and 1.13 from `sat`: similar words, similar readings.

These are hand-picked teaching numbers, not learned features. The table has
three words and two numbers per word. It reappears in 03A so that only the
new operation, combining rows, needs your attention.

**Complaint:** why not send one box per word instead?

## 2. A compact row replaces a giant checklist

A **one-hot** row has one box per vocabulary item: one is selected, the rest
are zero. Multiply that checklist by the embedding table and it selects the
same row as direct lookup, so lookup is that multiplication without the long checklist.

Every distinct pair of one-hot rows is equally far apart (1.41 in the notebook). The
checklist distinguishes identities but says nothing about related uses.

An embedding can give each selected token a much shorter row. A 50,000-word
vocabulary might use 32 numbers per selected row instead of 50,000 checklist
entries. The shared table still has 50,000 rows. Lookup avoids constructing
the giant checklist; it doesn't make the table disappear.

That is the first embedding job: compact features. The second needs learning.

**Complaint:** what practice could give two different word rows something useful
in common?

## 3. Give the rows a reason to change

Why not train the embedding table by itself? Training needs something to check
against, and a word's readings have nothing: nobody knows what `cat`'s numbers
should be, and "put `cat` near `dog`" assumes the very likeness we want found.
A *guess* can be checked. So the table learns as the front door of a model that
guesses the next word: each wrong guess is traced back to the readings it used,
and those get nudged.

Like a student's notes: nobody marks the notes, but notes that keep leading to
wrong exam answers get rewritten. **The table is the notes; next-word guessing is
the exam.** That's why embeddings are learned while a language model trains, never
apart from it.

The notebook supplies six questions: `cat` and `dog` each support `sat` and
`slept`; `bird` supports `flew` and `sang`.

This is a controlled learning game, not a claim that birds can never sleep.
The questions are hand-picked, not extracted from the six notes.

One trainable table fetches four-number input rows. Readings alone don't predict
anything, so a separate **prediction layer** turns each row into a score for all
seven vocabulary words: each candidate word has one weight per reading.
Both belong to the model, so both receive feedback and can change.
The integer input is only an address. The fetched row is an input to the
prediction layer, but a trainable weight of the whole model. Its random numbers
are drawn once at setup, then reused and updated, not redrawn for each word.

A score is a match. Multiply `cat`'s readings by a candidate's profile slot by
slot and add: with `cat` = [0.2, 0.8], `sat` = [0.9, 0.1] scores 0.26 and
`flew` = [0.1, 0.9] scores 0.74, so the model guesses `flew`. The card says `sat`.
The miss nudges `cat`'s row towards `sat`'s profile and away from `flew`'s; half a
step gives [0.6, 0.4], and now `sat` wins 0.58 to 0.42. `dog` has the same answers,
so its corrections pull it towards the same profiles. That is the whole mechanism.

After 250 updates, the recorded loss falls from about **2.0201 to 0.6932**. It
can't reach zero: every word has two right answers, so the best bet is 50/50,
which costs ln 2 = 0.6931.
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

The embedding to keep is the trained row in the embedding table, not the score
list. Discarding the prediction layer doesn't erase what the table learned, but
using it on a new job still needs evidence.

Shared use can teach shared features, but it doesn't require identical rows.
A predictor can also learn around fixed random rows. Transfer to different
examples needs a separate test.

The job decides what "alike" means: here, "followed by the same words". A
rhyming job would pull `cat` towards `hat` instead. Real language models do the same
at scale: the embedding table is their first layer, trained along with everything else.

**Complaint:** one row per word still can't tell which meaning a sentence intends.

## 4. Same ingredient, different dish

The `bark` in **the loud bark woke the cat** and in **the rough bark covered the
tree** fetches the same stored row: same word, same ID, same row. Think of the
embedding as a raw ingredient and the sentence as the dish. The ingredient never
changes; the dish gets its flavour from what it's cooked with. The cooking is done
by the layers after lookup, an RNN's running memory (03B) or attention in a
Transformer (Stage 04), which produce new numbers for each occurrence.

Training shapes the ingredient to be useful in every dish. A word with two
meanings is corrected by both kinds of sentence, so its row is a mix, leaning
towards the more common meaning (`bank`: mostly money, sometimes river). It
doesn't pick a meaning; it gives the sentence a good place to start.

In the notebook, averaging `bark` [0.6, 0.4] with `loud` gives [0.75, 0.25] (leans
dog), and with `rough` gives [0.35, 0.65] (leans tree). Averaging with one
neighbour is the crudest recipe: it can't tell which words matter or look far.
Learning that is the job of RNN memory and attention. In a Transformer the
ingredient also stays in the dish: each layer adds context on top of the word's row.

Similar usage also isn't synonymy: `happy` and `sad` fit similar sentence slots
while meaning opposite things. Nearby rows are clues, not replacement rules.

**Next complaint:** we wrote every practice card by hand. [03A](../../03-language-models/03A-training-skeleton-and-word-objectives.ipynb)
lets ordinary stories write them: CBOW hides a word and guesses it from its
neighbours. Batching sentences of different lengths, and keeping blank padding
seats out of the score, waits for [Stage 04 Part 3A](../../../04-transformers/03a-decoder-only-language-model-theory.ipynb), where batches first need it.

**Remember:** an ID picks a row; the row's numbers improve only because a model
uses them to guess, and the guessing job decides which words end up alike.
