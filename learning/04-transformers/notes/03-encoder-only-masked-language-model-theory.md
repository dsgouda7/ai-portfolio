# Encoder-Only Models: Learn by Filling Blanks First (Handwritten Theory Notes)

**Picking up from Part 2:** Section 1 chose a headline's category by averaging the encoder's word rows and adding a category layer. Every lesson came with a known label. This chapter asks where real encoders get theirs, and the answer changes how they are trained.

## Starting point: the headline classifier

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


### Where do the labels come from?

The headline classifier above needed a known category for every lesson. Real encoder-only models go to school twice. School one is **masked language modeling**: hide about 15% of the words behind `[MASK]` and ask for them back. The text is its own answer key, so any raw text works. `[MASK]` is a real token with its own learned row, every word still looks at every word, and the loss is taken only at the hidden positions. School two is **fine-tuning**: drop the guessing layer, attach a category layer on the averaged row, and train on a few labels, starting from school one's weights. The notebook's Section 1.5 shows the plumbing on the headline vocabulary; [Part 3](03-encoder-only-masked-language-model-theory.md) measures what school one buys.


## 1. Labels are the bottleneck

A classifier learns from examples with right answers, and a person has to write each answer. Raw text needs nobody. Our headline classifier also started from random numbers, so the same few labeled examples had to teach it two things at once: what the words mean, and which category to say.

The notebook measures the damage on short Wikipedia place paragraphs, where the job is to tell an unincorporated community from a census-designated place. With one labeled paragraph per kind, an encoder started from random numbers got 74.6% of held-back paragraphs right. Always guessing the more common kind gets 59.4%. It needed five labeled paragraphs per kind to reach 96.0%.

## 2. Hide words, and the text becomes its own teacher

**Mental model:** a fill-in-the-blank worksheet that writes itself. Cover about 15% of the words with `[MASK]`. The covered words are the answer key, so any pile of raw text can teach, and nobody labels anything. This is **masked language modeling** (MLM).

Three details matter:

- **`[MASK]` is a real word.** It has its own learned row and takes part in attention like any other word. It is not an empty gap.
- **Every word sees every word.** To fill a blank well, the encoder uses the words on both sides. The notebook tests this: with `Barlow is a [MASK]` on the left in both sentences, the guess flipped from `unincorporated` (85%) to `census` (100%) depending only on the words to the right.
- **Only hidden positions are graded.** The model makes a guess at every position, but the loss is taken only where a word was hidden. Without that filter the model could just copy the words it can see. The filter is the only place a "mask" removes anything. Wrecking every ungraded guess changed the loss by exactly 0.

## 3. What fill-in-the-blank teaches, and what it does not

After 1,500 steps the encoder filled 64.9% of blanks in paragraphs it had never read. The score hides a big difference between blanks. Words that the repeated sentence frame gives away were nearly perfect (`County` 100%, `is` 98%). Names were poor: the true county `Pike` got no more than 6% for any guess. For a state blank the model spread its chances over `Indiana` 44%, `Ohio` 33% and `Missouri` 17%.

It learned how these paragraphs are put together, not facts about places. A real encoder reads billions of words, so it learns far richer patterns. The principle is the same.

## 4. School two: keep the encoder, swap the top

Fine-tuning is the ordinary training loop with two changes.

| | School one: fill in the blanks | School two: your job |
|---|---|---|
| What sits on top | a guessing layer: one score per vocabulary word, at every position | a category layer on the averaged row |
| Where the loss is taken | only at hidden words | once per text, against its label |
| Labels | none | a few, written by people |
| Where the weights start | random numbers | school one's encoder |

The guessing layer only existed to produce school one's loss, so it is thrown away. Everything else the encoder learned is kept.

**What it bought, measured:** with one labeled paragraph per kind, the pretrained encoder reached 96.0% against 74.6% from random numbers. That matches what random numbers needed five labels per kind to reach, so about five times fewer labels in this toy. By 25 labels per kind the gap was gone (98.7% against 98.8%). The help is largest exactly when labels are scarcest.

## 5. What the toy cannot tell you

- 96 held-back paragraphs make each point worth about one paragraph, and each row averages five draws of which paragraphs are labeled.
- The label is easy, two-way, and comes from the paragraph's own wording. Real labels cost money and are often fuzzy.
- The "one hundred times fewer labels" sometimes quoted for large pretrained models was not measured here.
- Real encoders use word pieces, hide words with BERT's 80/10/10 rule (80% `[MASK]`, 10% a random word, 10% unchanged), often summarize with a special first token, and train on far more text.

## 6. Same idea, different blank

Masked words are one way to turn unlabeled text into questions. A decoder-only model hides the next word, always at the end of what it has read. An encoder-decoder such as T5 hides short stretches and writes them back. Stage 05's pretraining is the next-word version of this chapter's idea, at much larger scale.

## 7. Practical failure modes

- **Grading every position:** the model learns to copy and the loss looks wonderful.
- **Hiding padding or unknown words:** there is nothing to learn from guessing them.
- **Forgetting to load the pretrained weights:** fine-tuning silently starts from random numbers.
- **Letting school one read the held-back text:** the comparison then flatters pretraining.
- **Comparing runs with different labeled examples:** keep the labeled set identical when you change only the starting weights.

**Memory line: hide words so raw text becomes a teacher, grade only the hidden ones, keep the encoder and swap the top layer, and expect the help to shrink as labels grow.**
