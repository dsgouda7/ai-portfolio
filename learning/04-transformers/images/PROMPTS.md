# Image Prompts

Each image was generated from its prompt with Azure AI Foundry `MAI-Image-2.6`; regenerate by editing the prompt and rerunning the generator. Pending images stay as placeholders until a file exists.

## 04-reader-map.png

Status: generated (MAI-Image-2.6)

Used in: README.md — Reader map: what changes in each Part

> **Copilot image prompt**
> - **Target file:** `images/04-reader-map.png`
> - **Teaches:** You can distinguish familiar foundations from each new Transformer mechanism.
> - **Aspect ratio:** 16:9
> - **Prompt:** A clean hand-drawn whiteboard diagram on white, 16:9. Title at top: "Stage 04 route (teaching order, not history)". Six rounded cards in one left-to-right row joined by arrows. Card 1 (blue border): "Part 1" / "pieces and lookup rows" / tag "recap". Card 2 (orange): "Part 2" / "tokens look at tokens + position" / tag "new". Card 3 (orange): "Part 3" / "reusable block" / tag "new". Card 4 (orange with green stripe): "Part 4A / 4B" / "one growing tape (causal writing)" / tag "new + reuse". Card 5 (green with orange stripe): "Part 5A / 5B" / "source reader + target writer" / tag "reuse + new". Card 6 (green): "Part 6" / "modern block" / tag "refine + reuse". Under cards 1-3 a small caption "the cat sat on the mat"; under card 4 "aria heard"; under card 5 "source 3 1 4 1 -> target 1 4 1 3". Bottom-right legend with three swatches: blue "recap", orange "new mechanism", green "deliberate reuse". Large, sparse, correctly spelled text; nothing else.
> - **Must show:** All six Parts; both theory/lab pairs; distinct recap, new mechanism, and deliberate reuse labels; explicit teaching-order label.
> - **Must not show:** invented numbers, unreadable text, decorative clutter, logos, copyrighted characters
> - **Alt text:** Six cards show how token foundations lead to attention, blocks, causal writing, separate source memory, and modern refinements. Labels distinguish recap from new work and deliberate reuse.

## 04-block-family-comparison.png

Status: generated (MAI-Image-2.6; regenerated after accuracy review)

Used in: README.md — What is inside each block family?

> **Copilot image prompt**
> - **Target file:** `images/04-block-family-comparison.png`
> - **Teaches:** The writer with a separate source has one extra place to look: cross-attention.
> - **Aspect ratio:** 16:9
> - **Prompt:** A clean hand-drawn whiteboard diagram on white, 16:9. Title: "Three block families". Subtitle: "residual paths and normalization omitted here, not absent". Three vertical stacks side by side, each read top to bottom with downward arrows only. Stack 1 titled "Encoder": blue card "source 3 1 4 1", down to orange box "self-attention (sees all source positions)", down to green box "feed-forward (each position alone)". Stack 2 titled "Decoder-only": blue card "aria heard", down to orange box "causal self-attention (earlier positions only)", down to green box "feed-forward (each position alone)". Stack 3 titled "Encoder-decoder writer": blue card "target so far: start 1 4", down to orange box "causal self-attention (earlier target positions only)", down to orange box "cross-attention (looks at source memory)", down to green box "feed-forward (each position alone)". To the right of stack 3, a dashed blue box "source memory 3 1 4 1 (fixed, from encoder)" with ONE arrow pointing left into the cross-attention box only. No arrow points into the source memory. Large, sparse, correctly spelled text; nothing else.
> - **Must show:** Exact operation order in all three stacks; fixed source memory enters cross-attention only, with no arrow back into it; residual/normalization omission caveat.
> - **Must not show:** invented numbers, unreadable text, decorative clutter, logos, copyrighted characters
> - **Alt text:** Encoder and decoder-only blocks each have attention then a feed-forward step. A source-conditioned writer adds cross-attention between its causal self-attention and feed-forward step.

## 04-rope-in-real-path.png

Status: generated (MAI-Image-2.6; regenerated after accuracy review)

Used in: 02-attention-and-position.ipynb — Before the dials: where the question and label come from

> **Copilot image prompt**
> - **Target file:** `images/04-rope-in-real-path.png`
> - **Teaches:** Position turns the question and matching label before scoring, not the information that is delivered.
> - **Aspect ratio:** 16:9
> - **Prompt:** A clean hand-drawn whiteboard flow diagram on white, 16:9, one single left-to-right pipeline, no second panel. Title: "Where position enters attention". Far left: a row of six small blue cards "the" "cat" "sat" "on" "the" "mat" labelled "token states". One arrow from them splits into three blue boxes stacked vertically: top "Q: what am I looking for?", middle "K: what do I offer?", bottom "V: what do I deliver?". Q and K each pass through their own orange round dial icon labelled "rotate by position". V has NO dial; its arrow runs straight along the bottom labelled "V is not rotated". The rotated Q and rotated K arrows both enter one orange box "compare -> scaled scores", then arrow to orange box "mask (no illegal routes)", then arrow to orange box "softmax (weights sum to 1)". The softmax arrow and the long bottom V arrow both enter one green box "weighted blend of V", then arrow to green box "output". V never touches scores, mask, or softmax. Large, sparse, correctly spelled text; no numbers; nothing else.
> - **Must show:** Q and K rotate by position; V bypasses rotation and never touches scores, mask, or softmax; softmax weights and V meet only at the weighted blend.
> - **Must not show:** invented numbers, unreadable text, decorative clutter, logos, copyrighted characters
> - **Alt text:** Token states become queries, keys, and values. Only queries and keys rotate by position before scaled, masked comparison and softmax; the resulting weights blend unrotated values.

## 01-text-to-trainable-vectors-pipeline.png

Status: generated (MAI-Image-2.6; third attempt after accuracy review)

Used in: 01-token-embeddings-to-transformers.ipynb — 0. The Challenge (replaces the text-to-vectors Mermaid flowchart)

> **Copilot image prompt**
> - **Target file:** `images/01-text-to-trainable-vectors-pipeline.png`
> - **Teaches:** A tokenizer turns text into reusable pieces with stable IDs; an embedder turns each ID into a trainable vector that prediction feedback can improve.
> - **Aspect ratio:** 16:9 (2048x1152)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Title across the top in clean dark sans-serif: 'From text to trainable vectors'. Nine numbered step cards laid out as a snake: a TOP ROW of five cards read left to right (steps 1 to 5), then a curved arrow goes down on the right side, then a BOTTOM ROW of four cards read RIGHT TO LEFT (steps 6 to 9). Each card is a white rounded rectangle with a small colored circular number badge in its top-left corner, one large illustrative icon in the middle and a short bold label underneath. Thick smooth teal arrows connect consecutive cards. Step cards, exactly: 1 'Raw text': an unrolled paper scroll showing the handwritten sentence 'the cat sat on the mat'. 2 'Tokenizer': a pair of silver scissors cutting a paper strip of text at the gaps between words. WORD COLOR CODE used consistently in steps 3, 4 and 6: the = blue, cat = teal, sat = purple, on = orange, mat = green. 3 'Reusable pieces': SIX rounded tiles in one single horizontal row, reading left to right exactly 'the' 'cat' 'sat' 'on' 'the' 'mat'. The word 'the' appears TWICE, as the first and the fifth tile; both are blue. Colors in order: blue, teal, purple, orange, blue, green. 4 'Stable vocabulary IDs': six luggage tags hanging from one string, reading exactly 4 5 6 7 4 8, colored in the same order: blue, teal, purple, orange, blue, green. 5 'Embedding lookup': a wooden card-catalogue cabinet with numbered drawers, one drawer pulled out and glowing, lifting out a short row of small colored cubes. 6 'Trainable vector per position': six vertical columns of small cubes standing side by side, one column per word, ALL exactly eight cubes tall. Each column is a single solid color, in order: blue, teal, purple, orange, blue, green, so the two blue columns are identical twins. 7 'Transformer computations': a glowing compact machine with interlocking gears and thin light threads crossing between six input slots. 8 'Prediction loss': an archery target with one arrow landing slightly off the bullseye and a small red gap marker between arrow and center. 9 'Backprop updates used rows': the SAME wooden card-catalogue cabinet as step 5, its pulled-out drawer showing a few rows, of which only the blue, teal, purple, orange and green rows glow and are being adjusted by a small wrench and a pencil, while other rows stay dull. A small coral pill-shaped tag in the card's top-right corner reads exactly 'same table as step 5'. Above the top row, two thin grey brackets with small grey captions: one bracket spanning cards 1 to 4 captioned 'Tokenizer: what pieces?', and one bracket spanning only card 5 captioned 'Embedder: what numbers?'. There is NO dashed arrow and no text in the gap between the rows except the single curved teal arrow from card 5 down to card 6. Color accents: teal and blue for the tokenizer steps 1 to 4, violet for embedding steps 5 and 6, amber for step 7, coral red for steps 8 and 9. Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Exactly nine cards with the exact labels and numbers 1 to 9 in the snake order; title exact; six tiles reading the cat sat on the mat with 'the' twice; tags read 4 5 6 7 4 8; six equal-height single-color vector columns; the same color per word across tiles, tags and columns; card 9 shows the step 5 cabinet and the exact tag 'same table as step 5'; two bracket captions above the top row; all text legible and correctly spelled.
> - **Must not show:** Any other words or numbers; logos; Azure or Microsoft icons; people or faces; real cats; mathematical formulas; neural network node-and-edge diagrams; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** Nine illustrated steps: a sentence is cut into reusable pieces, each piece gets a stable ID, IDs pull trainable vectors from a table, a Transformer computes a prediction, the loss measures the miss, and feedback updates only the table rows that were used.
> - **Regenerate:** save this entry as a one-item JSON manifest beside the image, then run `python scripts/generate_illustrations.py --manifest <that file> --force` from `learning/03-language-model-foundations/03-language-models`.
