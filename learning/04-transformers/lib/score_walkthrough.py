"""The hand-set numbers behind Section 7's score walkthrough, so the notebook shows only the steps."""

import torch

# sat's question, and the key and value that cat advertises and delivers (8 numbers each)
SAT_QUESTION = torch.tensor([0.8, 0.4, 0.9, 0.1, 0.2, 0.3, 0.1, 0.7], dtype=torch.float64)
CAT_KEY = torch.tensor([0.9, 0.5, 0.8, 0.2, 0.1, 0.1, 0.0, 0.8], dtype=torch.float64)
CAT_VALUE = torch.tensor([10, 8, 9, 7, 1, 2, 1, 1], dtype=torch.float64)

# sat's question dotted with the key of: the, cat, sat, on, the, mat
SAT_RAW_SCORES = torch.tensor([0.99, 2.27, 1.16, 0.85, 0.83, 1.56], dtype=torch.float64)
