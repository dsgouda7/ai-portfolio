# Image Prompts

Unless noted otherwise, images were generated from their prompts with Azure AI Foundry
`MAI-Image-2.6`. Individual entries identify other or unspecified generators. Pending images
stay as placeholders until a file exists.

## 02-robot-block-workshop.png

Status: generated with the available image-generation tool (model not exposed); transparent
edges flattened onto a warm off-white background.

Used in: 02-complete-transformer-block.ipynb, alongside the exact block diagram.

> **Image prompt**
> - **Target file:** `images/02-robot-block-workshop.png`
> - **Teaches:** A playful workshop analogy for a block that gathers context, preserves earlier information, and processes each token separately.
> - **Aspect ratio:** Wide landscape, approximately 16:9.
> - **Prompt:** Create one original PNG illustration for the target file `learning/04-transformers/images/02-robot-block-workshop.png`.
>
>   Semantic anchor: a humorous, beginner-friendly companion to a technically correct pre-normalized Transformer block diagram. The reader already knows the sentence 'the cat sat on the mat'. The six colored tiles in the image represent its six token positions. The image is a metaphor for the forward pass of ONE Transformer block, not a fictional character or a literal depiction of neural-network hardware.
>
>   Aspect ratio: wide landscape, approximately 16:9. Make it richly illustrated, charming, highly legible, with a warm off-white background, subtle dot-grid, soft teal and green accents, appealing dimensional shading, clean separations, and a light visual joke. Invent a completely new friendly humanoid workshop robot with a rounded oval screen face, small desk-lamp antenna, soft sage-green and cream casing, and uncomplicated hands. It is an overworked but cheerful helper trying to do every job at once; show a little sweat drop and comically too many magnifying glasses. The robot must be a wholly original character: do not copy, imitate, or evoke a recognizable character, franchise, comic artist's style, vehicle-based robot, superhero, helmet silhouette, insignia, or logo.
>
>   Layout: a visually clear left-to-right workshop conveyor, with generous margins and seven distinct small stations. Maintain the SAME six colored position tiles, with the same count from the beginning to the end. First, the input tiles arrive. Second, the robot gently adjusts a large middle-position dial (normalize). Third, the robot peers at the tiles through several different colored magnifying glasses, all looking at the same group of tiles (parallel attention views; do not depict a separate robot per word). Fourth, a circular plus junction combines the attention update with a preserved copy of the input. Fifth, a second matching dial (normalize again). Sixth, six small separate workbenches, with exactly one tile at each bench and no mixing between benches (per-token feed-forward step). Seventh, a second circular plus junction combines that update with a preserved copy of the state after the first junction. Continue to six output tiles. Illustrate exactly two green bypass ribbons: the first starts BEFORE the first dial and rejoins at the FIRST plus; the second starts AFTER the FIRST plus and rejoins at the SECOND plus. The green ribbons bypass both their respective dial and work area. No other arrows, bypasses, or processing steps.
>
>   Use the plus symbols only where the two additions occur. Do not write any words, captions, labels, letters, numerals, equations, or speech bubbles anywhere in the image; explanatory labels will be supplied by notebook text. Do not include logos, trademarks, famous characters, watermarks, vehicles, weapons, or brand-resembling robot silhouettes.
> - **Must show:** One original robot, six input and output tiles, attention views, individual workbenches, and two residual additions.
> - **Must not show:** Copyrighted characters, logos, invented labels, or claims that the robot is a real model.
> - **Alt text:** A friendly workshop robot uses several lenses to inspect colored token tiles. Two dials, two plus signs, separate workbenches, and green shortcut lines accompany the block diagram.
> - **Accuracy note:** The lenses appear above individual tiles and the shortcut lines are schematic. The notebook explains that each head can look across allowed tokens and refers to the adjacent diagram for exact residual wiring.

## 04-reader-map.png

Status: generated (MAI-Image-2.6; regenerated for the five-Part route)

Used in: README.md — Reader map: what changes in each Part

> **Copilot image prompt**
> - **Target file:** `images/04-reader-map.png`
> - **Teaches:** You can distinguish each new Transformer mechanism from deliberate reuse.
> - **Aspect ratio:** 16:9
> - **Prompt:** A clean hand-drawn whiteboard diagram on white, 16:9. Title at top: "Stage 04 route (teaching order, not history)". Five rounded cards in one left-to-right row joined by arrows. Card 1 (orange): "Part 1" / "tokens look at tokens + position" / tag "new". Card 2 (orange): "Part 2" / "reusable block" / tag "new". Card 3 (orange with green stripe): "Part 3A / 3B" / "one growing tape (causal writing)" / tag "new + reuse". Card 4 (green with orange stripe): "Part 4A / 4B" / "source reader + target writer" / tag "reuse + new". Card 5 (green): "Part 5" / "modern block" / tag "refine + reuse". Under cards 1-2 a small caption "the cat sat on the mat"; under card 3 "aria heard"; under card 4 "source 3 1 4 1 -> target 1 4 1 3". Bottom-right legend with two swatches: orange "new mechanism", green "deliberate reuse". Large, sparse, correctly spelled text; nothing else.
> - **Must show:** All five Parts; both theory/lab pairs; distinct new mechanism and deliberate reuse labels; explicit teaching-order label.
> - **Must not show:** invented numbers, unreadable text, decorative clutter, logos, copyrighted characters
> - **Alt text:** Five cards show how attention leads to blocks, causal writing, separate source memory, and modern refinements. Labels distinguish new work from deliberate reuse.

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

Used in: 01-attention-and-position.ipynb — Before the dials: where the question and label come from

> **Copilot image prompt**
> - **Target file:** `images/04-rope-in-real-path.png`
> - **Teaches:** Position turns the question and matching label before scoring, not the information that is delivered.
> - **Aspect ratio:** 16:9
> - **Prompt:** A clean hand-drawn whiteboard flow diagram on white, 16:9, one single left-to-right pipeline, no second panel. Title: "Where position enters attention". Far left: a row of six small blue cards "the" "cat" "sat" "on" "the" "mat" labelled "token states". One arrow from them splits into three blue boxes stacked vertically: top "Q: what am I looking for?", middle "K: what do I offer?", bottom "V: what do I deliver?". Q and K each pass through their own orange round dial icon labelled "rotate by position". V has NO dial; its arrow runs straight along the bottom labelled "V is not rotated". The rotated Q and rotated K arrows both enter one orange box "compare -> scaled scores", then arrow to orange box "mask (no illegal routes)", then arrow to orange box "softmax (weights sum to 1)". The softmax arrow and the long bottom V arrow both enter one green box "weighted blend of V", then arrow to green box "output". V never touches scores, mask, or softmax. Large, sparse, correctly spelled text; no numbers; nothing else.
> - **Must show:** Q and K rotate by position; V bypasses rotation and never touches scores, mask, or softmax; softmax weights and V meet only at the weighted blend.
> - **Must not show:** invented numbers, unreadable text, decorative clutter, logos, copyrighted characters
> - **Alt text:** Token states become queries, keys, and values. Only queries and keys rotate by position before scaled, masked comparison and softmax; the resulting weights blend unrotated values.

## 01-attention-route.png

Status: generated (MAI-Image-2.6; replaces a Mermaid diagram; checked for label and arrow accuracy)

Used in: 01-attention-and-position.ipynb, focused/01-attention-position-and-qkv-focused.ipynb

> **Copilot image prompt**
> - **Target file:** `images/01-attention-route.png`
> - **Teaches:** Attention turns each token's own row into a context-aware row by asking, matching and blending; position must enter where questions meet labels.
> - **Aspect ratio:** 16:9 (2048x1152)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Each step is a white rounded card with one large illustrative icon and a short bold dark label underneath. Thick smooth teal arrows connect steps. Title at top: 'How attention lets tokens talk'. Below the title, ONE horizontal row of SIX equal-width white cards joined by five teal arrows, and NO number badges anywhere. Each card has one icon and exactly one label under it. From left to right: FIRST card, label 'Token embeddings', icon: six small word tiles 'the' 'cat' 'sat' 'on' 'the' 'mat', each on a short stack of colored cubes. SECOND card, label 'Q/K/V projections', icon: three glass lenses tinted blue, amber and green, tagged 'Q', 'K', 'V'. THIRD card, label 'Compare Q with K', icon: a blue 'Q' card touching an amber 'K' card under a magnifying glass, with a spark. FOURTH card, label 'Softmax routing weights', icon: a small mixing desk with six vertical sliders, one pushed high and glowing. FIFTH card, label 'Blend V', icon: a glass bowl where green drops swirl together. SIXTH card, label 'Contextual token vectors', icon: the same six word tiles, each cube stack now multicolored. ABOVE the THIRD card only, a smaller card labelled 'Position' with a ruler icon marked 1 to 6. A dashed orange arrow points DOWN from the Position card into the top edge of the THIRD card 'Compare Q with K'. Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Six separate cards in one row with the exact labels in order, each label once; no number badges; Position card above the third card with a dashed arrow into it only; title exact.
> - **Must not show:** Any words or numbers other than those specified; logos; Azure, Microsoft, Meta or other brand icons; people or faces; animals; mathematical formulas; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** Six steps: token rows pass through Q, K and V lenses, questions are compared with labels, softmax turns matches into routing weights, values are blended, and every token ends with a context-aware row. Position enters where queries meet keys.

## 02-transformer-block.png

Status: generated (MAI-Image-2.6; replaces a Mermaid diagram; checked for label and arrow accuracy)

Used in: 02-complete-transformer-block.ipynb, focused/02-transformer-block-focused.ipynb

> **Copilot image prompt**
> - **Target file:** `images/02-transformer-block.png`
> - **Teaches:** A Transformer block normalizes, lets tokens talk, adds the result back, then lets each token think on its own and adds that back; two express lanes keep the original signal flowing.
> - **Aspect ratio:** 16:9 (2048x1152)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Each step is a white rounded card with one large illustrative icon and a short bold dark label underneath. Thick smooth teal arrows connect steps. Title at top: 'One Transformer block (repeated, same shape in and out)'. A single left-to-right main road with seven stops: 'Token states' (six colored cube stacks), then 'Normalize' (a volume knob turned to the middle), then 'Multi-head attention' (several small spotlights shining from different angles onto the row of cube stacks), then the first circular junction labelled 'Add residual' showing a big plus sign, then 'Normalize' (the same volume knob), then 'Per-token FFN' (six separate small workbenches side by side, one per token, each with a tiny gear), then the second circular junction labelled 'Add residual' with a big plus sign. Two curved green express lanes arc ABOVE the main road: the first starts at 'Token states' and lands in the first 'Add residual' junction, skipping 'Normalize' and 'Multi-head attention'; the second starts at the first 'Add residual' junction and lands in the second 'Add residual' junction, skipping the second 'Normalize' and 'Per-token FFN'. Label the express lanes once with small green text 'residual path: the original signal skips ahead'. Small grey caption under 'Multi-head attention': 'tokens talk'. Small grey caption under 'Per-token FFN': 'each token thinks alone'. Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Seven stops with the exact labels in order; exactly two green express lanes landing in the two plus junctions; exact title and captions.
> - **Must not show:** Any words or numbers other than those specified; logos; Azure, Microsoft, Meta or other brand icons; people or faces; animals; mathematical formulas; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** One Transformer block: token states are normalized, pass through multi-head attention and are added back through a residual path, then normalized again, passed through a per-token feed-forward network and added back through a second residual path.

## 05-modern-decoder-forward-path.png

Status: generated (MAI-Image-2.6; replaces a Mermaid diagram; checked for label and arrow accuracy)

Used in: 05-modern-decoder-only-llm.ipynb

> **Copilot image prompt**
> - **Target file:** `images/05-modern-decoder-forward-path.png`
> - **Teaches:** A modern decoder-only LLM keeps the same job (predict the next token) but swaps in RMSNorm, RoPE, grouped-query attention and SwiGLU inside each repeated block.
> - **Aspect ratio:** 16:9 (2048x1152)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Each step is a white rounded card with one large illustrative icon and a short bold dark label underneath. Thick smooth teal arrows connect steps. Title at top: 'One token through a modern decoder-only LLM'. Layout in three zones from left to right. LEFT ZONE (two cards stacked vertically): card 1 'Token IDs' (blank luggage tags) above card 2 'Tied token embeddings' (a wooden card-catalogue cabinet with a small chain-link badge). MIDDLE ZONE: one large rounded panel with a dashed violet border and a violet header text 'repeated decoder block'. Inside it, eight cards read like two lines of text: top line left to right: card 3 'RMSNorm: control scale' (a volume knob), card 4 'Q/K/V projections' (three tinted lenses with tags Q, K, V), card 5 'RoPE: mark relative position' (a compass-like dial with a rotating arrow), card 6 'Grouped-query attention: gather visible context' (several question bubbles sharing fewer filing drawers); a thin arrow returns from card 6 down to the start of the bottom line; bottom line left to right: card 7 'Residual addition' (a circular junction with a big plus sign), card 8 'RMSNorm' (the volume knob), card 9 'SwiGLU FFN: filter token features' (a row of small valves letting some beads through), card 10 'Residual addition' (the plus junction). RIGHT ZONE (two cards stacked vertically): card 11 'Vocabulary logits' (a scoreboard of vertical bars, one tallest) above card 12 'Next-token loss and backprop' (an archery target with an arrow near the center and a curved orange arrow pointing backwards). Arrows: card 2 to card 3; card 10 to card 11; card 11 down to card 12. Every card has a small circular number badge with its number 1 to 12. No other numbers anywhere. Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Twelve cards with exact labels and badges 1-12; cards 3-10 and only those are inside the dashed panel headed 'repeated decoder block'; title exact.
> - **Must not show:** Any words or numbers other than those specified; logos; Azure, Microsoft, Meta or other brand icons; people or faces; animals; mathematical formulas; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** Twelve steps: token IDs fetch tied embeddings, then a repeated block applies RMSNorm, Q/K/V projections, RoPE, grouped-query attention and a residual addition, then RMSNorm, a SwiGLU feed-forward network and another residual addition; finally vocabulary logits feed the next-token loss and backpropagation.

## 05-rmsnorm-vs-layernorm.png

Status: generated (MAI-Image-2.6; replaces a Mermaid diagram; checked for label and arrow accuracy)

Used in: 05-modern-decoder-only-llm.ipynb

> **Copilot image prompt**
> - **Target file:** `images/05-rmsnorm-vs-layernorm.png`
> - **Teaches:** LayerNorm recenters and rescales; RMSNorm only rescales, so an offset survives while overall size is controlled.
> - **Aspect ratio:** 16:9 (1536x864)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Each step is a white rounded card with one large illustrative icon and a short bold dark label underneath. Thick smooth teal arrows connect steps. Title at top: 'Two ways to tame a token vector'. Each of the three bar charts has exactly FIVE bars and a dashed horizontal baseline labelled '0'. LEFT card 'Token vector uneven scale': five tall blue bars, all standing ON the 0 baseline, heights from left to right exactly 2, 4, 3, 1, 5 units (so bar 5 is tallest, bar 4 shortest). Two arrows fan out to the right. TOP ROW: card 'LayerNorm recenter + rescale' (a spirit level and a volume knob), arrow to result card 'mean near 0; RMS near 1' with five green bars measured from the 0 baseline, exactly: bar 1 DOWN 1 unit, bar 2 UP 1 unit, bar 3 at 0 (a thin line), bar 4 DOWN 2 units, bar 5 UP 2 units. BOTTOM ROW: card 'RMSNorm rescale only' (just a volume knob), arrow to result card 'offset remains; RMS near 1' with five green bars all standing on the 0 baseline, heights exactly 1, 2, 1.5, 0.5, 2.5 units (the input shape, just half as tall). Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Five cards with exact labels; input bars 2,4,3,1,5 on the baseline; LayerNorm result -1,+1,0,-2,+2 around 0; RMSNorm result 1,2,1.5,0.5,2.5 on the baseline; title exact.
> - **Must not show:** Any words or numbers other than those specified; logos; Azure, Microsoft, Meta or other brand icons; people or faces; animals; mathematical formulas; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** A token vector with uneven scale goes two ways. LayerNorm recenters and rescales it, so its mean is near zero and RMS near one. RMSNorm only rescales it, so its offset remains while RMS is near one.

## 05-swiglu-gate.png

Status: generated (MAI-Image-2.6; replaces a Mermaid diagram; checked for label and arrow accuracy)

Used in: 05-modern-decoder-only-llm.ipynb

> **Copilot image prompt**
> - **Target file:** `images/05-swiglu-gate.png`
> - **Teaches:** SwiGLU lets a learned gate decide, feature by feature, how much of the candidate content passes, then projects back into the residual stream.
> - **Aspect ratio:** 16:9 (1536x864)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Each step is a white rounded card with one large illustrative icon and a short bold dark label underneath. Thick smooth teal arrows connect steps. Title at top: 'SwiGLU: a gate decides what passes'. On the left a card 'Token vector' with a stack of colored cubes. It splits into two parallel rows. TOP ROW card 'Candidate projection': a short conveyor belt carrying a row of colorful beads (the content). BOTTOM ROW card 'Gate projection + SiLU': a row of small amber valves, some open wide, some half open, some closed. Both rows meet in a card 'Feature-wise gate': each bead passes through its own valve, marked with a small multiplication sign; some beads come out bigger, some smaller, some faded. Then a card 'Output projection': a funnel narrowing back to the original width. Then a final card 'Residual stream': a calm green river flowing right. Colors: blue input, indigo content path, amber gate path, green residual stream. Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Exactly six cards with the exact labels; two parallel paths that meet at the feature-wise gate; title exact.
> - **Must not show:** Any words or numbers other than those specified; logos; Azure, Microsoft, Meta or other brand icons; people or faces; animals; mathematical formulas; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** A token vector splits into candidate content and a gate path with SiLU. The gate multiplies the content feature by feature, an output projection returns it to model width, and the result joins the residual stream.

## 05-gqa-groups.png

Status: generated (MAI-Image-2.6; replaces a Mermaid diagram; checked for label and arrow accuracy)

Used in: 05-modern-decoder-only-llm.ipynb

> **Copilot image prompt**
> - **Target file:** `images/05-gqa-groups.png`
> - **Teaches:** Grouped-query attention lets many query heads ask different questions while sharing fewer key/value stores.
> - **Aspect ratio:** 16:9 (1536x864)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Each step is a white rounded card with one large illustrative icon and a short bold dark label underneath. Thick smooth teal arrows connect steps. Title at top: 'Grouped-query attention: 8 questions, 4 shared answer stores'. TOP ROW: eight small blue speech-bubble icons with a question mark, labelled exactly 'Q0' 'Q1' 'Q2' 'Q3' 'Q4' 'Q5' 'Q6' 'Q7', arranged in four pairs with a little gap between pairs. BOTTOM ROW: four indigo filing-cabinet icons labelled exactly 'KV group 0', 'KV group 1', 'KV group 2', 'KV group 3'. Arrows: Q0 and Q1 both point down to KV group 0; Q2 and Q3 to KV group 1; Q4 and Q5 to KV group 2; Q6 and Q7 to KV group 3. Small grey caption at the bottom: 'each pair of questions reads the same keys and values'. Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Exactly eight query bubbles Q0-Q7 and four KV cabinets 0-3; each pair points to exactly one cabinet in order; title and caption exact.
> - **Must not show:** Any words or numbers other than those specified; logos; Azure, Microsoft, Meta or other brand icons; people or faces; animals; mathematical formulas; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** Eight query heads are grouped in pairs; each pair reads one shared key/value group, so four key/value groups serve eight questions.

## 05-gqa-rope-attention.png

Status: generated (MAI-Image-2.6; replaces a Mermaid diagram; checked for label and arrow accuracy)

Used in: 05-modern-decoder-only-llm.ipynb

> **Copilot image prompt**
> - **Target file:** `images/05-gqa-rope-attention.png`
> - **Teaches:** In the modern attention block, only queries and keys are rotated by RoPE before scoring; values carry content unrotated.
> - **Aspect ratio:** 16:9 (2048x1152)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Each step is a white rounded card with one large illustrative icon and a short bold dark label underneath. Thick smooth teal arrows connect steps. Title at top: 'Where RoPE turns: queries and keys, not values'. On the left a card 'Normalized token states' with six cube stacks. Three horizontal paths leave it. TOP PATH: card 'Query heads' (blue question bubbles), arrow to card 'RoPE' (a compass-like dial), arrow to card 'Causal scores'. MIDDLE PATH: card 'Shared key heads' (amber label tags), arrow to a second card 'RoPE' (the same dial), arrow to the SAME 'Causal scores' card. The key path ends there and does not continue anywhere else. 'Causal scores' shows a square grid where only the lower-left triangle is filled with glowing cells and the upper-right triangle is greyed out. BOTTOM PATH: card 'Shared value heads' (green content boxes) with small grey text '(not rotated)', one straight arrow to card 'Weighted values' (a glass bowl blending green content). Exactly one more arrow: from 'Causal scores' straight down into 'Weighted values'. 'Weighted values' receives exactly two arrows: one from 'Shared value heads' and one from 'Causal scores'. No arrow goes from any RoPE card to 'Weighted values'. Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Seven cards with exact labels; RoPE only on query and key paths; key path ends at Causal scores; Weighted values receives arrows only from Shared value heads and Causal scores; title exact.
> - **Must not show:** Any words or numbers other than those specified; logos; Azure, Microsoft, Meta or other brand icons; people or faces; animals; mathematical formulas; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** Normalized token states feed query heads, shared key heads and shared value heads. Queries and keys are rotated by RoPE before causal scores are computed; values are not rotated, and the scores weight them to produce the output.

## 05-tinymodernlm-shapes.png

Status: generated (MAI-Image-2.6; replaces a Mermaid diagram; checked for label and arrow accuracy)

Used in: 05-modern-decoder-only-llm.ipynb

> **Copilot image prompt**
> - **Target file:** `images/05-tinymodernlm-shapes.png`
> - **Teaches:** TinyModernLM is a short pipeline whose shapes stay readable: IDs become 64-wide rows, two blocks keep that shape, and tied weights turn rows back into word scores.
> - **Aspect ratio:** 16:9 (1536x864)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Each step is a white rounded card with one large illustrative icon and a short bold dark label underneath. Thick smooth teal arrows connect steps. Title at top: 'TinyModernLM end to end'. Five cards in one left-to-right row joined by arrows: 1 'IDs (B,T)': a small flat grid of blank tags. 2 'Embedding (B,T,64)': a translucent 3D block of cubes. 3 '2 x ModernDecoderBlock': two stacked machine blocks with a small badge 'x2'. 4 'Final RMSNorm': a volume knob. 5 'Tied logits (B,T,64)': a scoreboard of vertical bars. A dashed violet line with a chain-link icon and the small text 'same weights' arcs HIGH ABOVE the whole row, starting on top of card 2 'Embedding (B,T,64)' (the second card) and ending on top of card 5 'Tied logits (B,T,64)' (the LAST card on the far right). It passes over cards 3 and 4 without touching them. No number badges. Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Five cards with exact labels; the dashed 'same weights' arc connects the Embedding card and the last card Tied logits only; title exact.
> - **Must not show:** Any words or numbers other than those specified; logos; Azure, Microsoft, Meta or other brand icons; people or faces; animals; mathematical formulas; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** Token IDs of shape B by T become 64-wide embeddings, pass through two modern decoder blocks and a final RMSNorm, and become tied logits; the embedding and output share the same weights.

## 05-config-bridge.png

Status: generated (MAI-Image-2.6; replaces a Mermaid diagram; checked for label and arrow accuracy)

Used in: 05-modern-decoder-only-llm.ipynb

> **Copilot image prompt**
> - **Target file:** `images/05-config-bridge.png`
> - **Teaches:** A model configuration file is part of the model contract: it is checked, mapped to standard field names and written so the next notebook rebuilds the same architecture.
> - **Aspect ratio:** 16:9 (1536x864)
> - **Prompt:** A rich, friendly, modern technical illustration in the spirit of a cloud architecture diagram, but with custom hand-crafted icons: soft isometric 3D-style icons with gentle gradients and soft shadows, on a warm off-white background with a very faint dot grid. Each step is a white rounded card with one large illustrative icon and a short bold dark label underneath. Thick smooth teal arrows connect steps. Title at top: 'From teaching config to a reusable model contract'. Five cards in one left-to-right row joined by arrows: 1 'Teaching config': a clipboard listing exactly three short lines 'vocab_size', 'd_model', 'n_layers'. 2 'Validate dimensions': a ruler and a green checkmark. 3 'Map Llama-style fields': exactly three rows, each a small light tag on the LEFT with a thin arrow pointing RIGHT to a darker tag: row 1 'd_model' -> 'hidden_size'; row 2 'n_layers' -> 'num_hidden_layers'; row 3 'n_kv_heads' -> 'num_key_value_heads'. 4 'Write model-config.json': a document icon with curly braces. 5 'Next notebook rebuilds the model': a blueprint turning into a small assembled machine block. Text must be sharp, horizontal, correctly spelled and fully legible; generous margins; nothing cropped.
> - **Must show:** Five cards with exact labels; clipboard lists vocab_size, d_model, n_layers; the three mappings point exactly d_model->hidden_size, n_layers->num_hidden_layers, n_kv_heads->num_key_value_heads; title exact.
> - **Must not show:** Any words or numbers other than those specified; logos; Azure, Microsoft, Meta or other brand icons; people or faces; animals; mathematical formulas; watermarks; misspellings; cropped text; extra cards.
> - **Alt text:** A teaching configuration is validated, mapped to Llama-style field names and written to model-config.json, so the next notebook can rebuild the same model.
