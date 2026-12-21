# Does the Writer Use Its Source? Handwritten Theory Notes

**Plain-English starting point:** In Part 2, a writer could look at every word of a separate source. When we trained it on a book its loss fell, but that does not say it used the source. This chapter builds a job where the source decides every answer, so we can tell.

## 1. A job with one right answer

Reverse a list of words.

```text
source:   the  cat  sat  on   the  mat
answer:   mat  the  on   sat  cat  the   <EOS>
```

The source is random words rather than sentences, so grammar gives the writer no free hints. The two `the`s are the point: the writer has to fetch the last one first and the first one last. It cannot ask for "the word `the`". It has to ask for a place.

The source has 6 words and the answer has 7 slots (six words and `<EOS>`), so the table that compares them is not square.

**Memory line: give the writer a job only the source can solve.**

## 2. The same layers as Part 2

A reader looks at every source word in both directions and makes a **memory**: one row per source word. A writer does three things in order: look back at the words it has written, read the source through cross-attention, then think about each word on its own. Cross-attention is attention with the questions coming from the writer and the labels and deliveries coming from the memory.

## 3. Is the source used?

Test it by taking the source away. On 500 held-back examples:

- With the right source, the writer got every word of every answer right.
- With its neighbour's source, it got about one word in ten right, which is what picking one of ten words by luck gives.

If swapping the source ruins the answer, the writer was using the source.

**Memory line: swap the source and see if the skill goes with it.**

## 4. Why keep a row for every source word?

A cheaper idea: average the memory into one note and hand the writer only that. We tried it, with the same training:

| | A row per source word | One averaged note |
|---|---|---|
| Single words right | 100% | about 70% |
| Whole answers right | 100% | about 35% |

One note does not fall to guessing. The reader's attention had already mixed position into every row, so the average still carries some order. But whole answers are where it hurts. Trying about four times the training helped but did not close the gap, so this is a slower, weaker road for this job, not a proof it can never work.

### An average can happen before or after context

Average raw word rows and `cat sat` has the same total as `sat cat`. Add one fixed
position row per slot before averaging and both still sum the same two word rows
and the same two position rows. The notebook's tiny example gives `[1.5, 2.5]`
for both orders.

Our one-note reader averages later, after position-aware attention has changed the
rows according to their surroundings. Reordering words can change the rows
themselves, not merely their order in the sum. Some order can therefore survive.
What the writer loses is separately addressable source positions. That is a
different limitation from averaging raw lookups before any context was gathered.

## 5. Practice is not writing

During practice the writer is handed the correct earlier words. When writing, it uses its own. One early slip then changes every later input, and the later steps never practised on inputs with that slip in them.

The strong writer showed no gap between the two. The one-note writer got about 85% of words right in practice and about 70% when writing. That is why we report writing accuracy as the main number.

## 6. Is it looking at the right word?

A right answer is good evidence but not proof of the lookup. Cross-attention gives, for every writing step, a weight on every source word. For our sentence, steps 1 to 6 looked hardest at source words 6 down to 1, in the last writer layer. The two `the`s were fetched from different places: by position, not by word.

Treat this as a view, not an explanation. The table averages four heads, earlier layers are messier, and attention shows where the writer looked, not everything that shaped the word it wrote.

## What can go wrong

| Symptom | Likely cause |
|---|---|
| Loss falls but you cannot tell if the source matters | The task has many plausible answers; use a job with one |
| High accuracy in practice, low when writing | Slips compound once the writer uses its own words |
| Memory shrinks and long answers fail first | One note, or too few rows, for the amount of source |
| A clean attention map is taken as the whole story | Averaging heads hides other routes |
| A toy result is called translation | Reversal shows mechanics, not language understanding |

**One sentence to keep:** A writer that really uses its source falls apart when the source is swapped, and its cross-attention table shows where it looked.
