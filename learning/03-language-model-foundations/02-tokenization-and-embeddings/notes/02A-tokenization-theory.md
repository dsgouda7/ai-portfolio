# Tokenization: Handwritten Theory

Read alongside [02A - Tokenization](../02A-tokenization.ipynb). Then continue with
[02B - Embeddings](../02B-embeddings.ipynb) and its [notes](02B-embeddings-theory.md).

**Carry-in:** the piano lab already trained note IDs with an LSTM. Here we open up where
IDs come from. Text replaces notes because choosing pieces now needs explanation.

Our map is text -> pieces -> IDs -> fetched rows -> context processing -> scores ->
checked answer. This note covers the first two arrows: pieces and IDs. The running
sentence is **the sleepy cat sat on the mat**.

## 1. A note is not yet a model input

Start with **the sleepy cat sat on the mat**. You can read it immediately;
a network needs numbers. Before picking those numbers, decide which text pieces
they will stand for.

One whole-word token is compact, but a new spelling needs a new entry.
Single characters can spell unfamiliar words using a known alphabet, but they
use more positions. The notebook checks both on six pet-sitter's notes.

The simplest word tokenizer counts every word, sorts them from most to least
common, and numbers them in that order: `the` appears eleven times, so it gets
ID 1. Repeated words reuse one ID, and small numbers for common words are only
a convention. But `sleepyhead` gets no ID at all, although all its letters are
available.

This matters later: more positions mean more work, while a bigger vocabulary
means more rows to learn. Neither extreme wins everywhere.

**Complaint:** can common fragments share a piece without making every new
word a special case?

## 2. BPE closes common seams

Picture a zipper. In plain words, BPE is one habit on repeat, in four steps:
start every word as letters plus an end marker `</w>`; count neighbouring
pairs; glue the most common pair everywhere; remember the glued piece as a new
vocabulary entry with the next free ID. Then count again, because the pieces
changed. Each round adds one entry, so the allowed vocabulary size decides how
many rounds run.

Try it by hand on `cat`, `sat` and `mat`. The letters and `</w>` take IDs 0 to 5.
`a` + `t` appears three times, so round 1 glues it: `c at </w>`, and `at` gets
ID 6. Now `at` + `</w>` appears three times, so round 2 glues that: `c at</w>`,
ID 7. A glued piece can be glued again. Frequent words get more votes, so they
shape the first pieces: on the pet notes, `e` + `</w>` wins round 1 because
`the` ends in `e`.

This is **byte-pair encoding**, or BPE. Our toy uses letters and the `</w>`
end-of-word marker so the joins remain visible. GPT-2 starts with bytes instead;
the byte alphabet supplies coverage for UTF-8 text.

Trained on the six pet notes for 18 rounds, `sleepy` goes from seven symbols,
including its marker, to one piece. A merge elsewhere can leave `sleepy` unchanged.

Ties need a fixed rule. After `at</w>` forms, `c`, `s` and `m` each pair with it
once; the toy takes the pair counted first, so `cat</w>` is glued next and the
others wait for later rounds, if the vocabulary budget allows them.

The merge list is ordered: a later join may depend on an earlier one.
Learning those joins and applying them to new text are separate jobs.
The next section replays the learned list on `sleepyhead`, keeping spare letters where needed.

**Complaint:** shorter strings are useful, but the model still needs numeric inputs.

## 3. Learn the joins, then freeze and replay them

The notebook builds BPE as one small class, `BPETokenizer`: start from letters plus
`</w>`, count neighbouring pairs (a word seen eleven times gives each pair
eleven votes), glue the winner, and remember it as a new vocabulary entry.
Its `tokenize` method learns an ordered list of glue
steps and keeps it in `merges`.

Using the tokenizer is a different job. `encode` keeps that list fixed and
replays it, step by step, on the new word. Do not learn extra joins while
encoding each example: then the same text could depend on when it was seen.
Order matters: step 7 glues `sl` + `e` only because step 6 already made `sl`.

With 20 learned merges, `sleepy` becomes one piece. Training with only eight
rounds leaves five pieces. The unseen `sleepyhead` reuses `sleepy` and keeps
`h`, `e`, `a`, and `d`, plus the `</w>` end marker.

The marker helps the toy respect word boundaries. Production byte tokenizers
handle text differently, but common pieces still get reused.

**Complaint:** this small rule is inspectable. Does a real tokenizer obey a
checkable input/output rule too?

## 4. Trust the round-trip, not a pretty token label

GPT-2 uses byte-level BPE with a pretrained vocabulary. The notebook inspects
IDs, raw token bytes, and the decoded text.

Leading space matters: ` cat` has ID 3797, while `cat` has ID 9246.
Those are different pieces, not two degrees of cat-ness.

The reliable check is exact reconstruction after encoding and decoding.
An isolated piece can look odd because of whitespace or byte boundaries.
That doesn't automatically mean the tokenizer broke the text.

For our six notes joined with newlines, the notebook measures 166 characters and
43 tokens, about 3.86 characters per token. That describes these notes,
not all languages or all writing.

**Complaint:** an ID is only an address. What does the model actually fetch with it?

**Next:** [02B - Embeddings](../02B-embeddings.ipynb) follows each ID to the row of numbers it
fetches and shows how practice teaches those numbers.

**Remember:** pieces choose the units, a vocabulary numbers them, and BPE builds pieces
by gluing the pairs it sees most often, then replays those glue steps on new text.
