"""Everything Part 1's setup cell needs, in one place.

`from lib.part1_setup import *` brings in the libraries (math, numpy, torch, torch.nn), the drawing helpers
(`visuals`, `slice_visuals`, `scaling_visuals`, `walkthrough`), the seed, and the familiar sentence
(`TOKENS`, `VOCAB`, `EMBEDDINGS`, `look_up`, `token_vectors`, `SEQ_LEN`, `D_INPUT`, `average`, `swapped_average`).
`start()` fixes the random seed and prints the six word vectors, so re-running the setup cell starts from the same numbers.
"""
import math
import warnings

import numpy as np
import torch
import torch.nn as nn

from lib import attention_slices as slice_visuals
from lib import attention_visuals as visuals
from lib import score_scaling as scaling_visuals
from lib import score_walkthrough as walkthrough
from lib.attention_basics_visuals import familiar_sentence

SEED = 11
visuals.configure_plots()
(TOKENS, VOCAB, EMBEDDINGS, look_up,
 token_vectors, SEQ_LEN, D_INPUT, average, swapped_average) = familiar_sentence()


def start():
    """Fix the random seed, print tensors with 3 decimals, and show the six word vectors of our sentence."""
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_printoptions(precision=3, sci_mode=False)
    warnings.filterwarnings("ignore")
    for position in range(SEQ_LEN):
        print(f"position {position}: {TOKENS[position]:>3} -> {token_vectors[position]}")
