"""Word-window datasets: each objective chooses its own input/answer pairs."""

from abc import ABC, abstractmethod

import torch
from torch.utils.data import Dataset


CAT_SENTENCE = "the cat sat on the mat"
CAT_WORDS = tuple(CAT_SENTENCE.split())
CAT_FAMILY_WORDS = tuple(dict.fromkeys(
    (*CAT_WORDS, "dog", "rug", "slept", "purring", "panting"),
))


def validate_window_ids(window_ids: torch.Tensor) -> None:
    # Check the windows once, before cutting them into questions and answers.
    if not isinstance(window_ids, torch.Tensor):
        raise TypeError("Word windows must be a tensor of IDs.")
    if window_ids.ndim != 2 or window_ids.shape[1] < 3 or window_ids.shape[1] % 2 == 0:
        raise ValueError("Word windows must have an odd width of at least three.")
    if window_ids.dtype != torch.long:
        raise TypeError("Word windows must use torch.long IDs.")
    if len(window_ids) == 0 or bool((window_ids < 0).any()):
        raise ValueError("Word windows must be nonempty and contain nonnegative IDs.")


class WindowDataset(Dataset, ABC):
    # A PyTorch Dataset: DataLoader only needs len(dataset) and dataset[i].
    # The base splits every window into its center word and its neighbours;
    # each subclass decides which of those are inputs and which are answers.
    """Turn word windows into aligned (input, answer) pairs."""

    def __init__(self, window_ids: torch.Tensor):
        validate_window_ids(window_ids)
        center = window_ids.shape[1] // 2
        self.center_ids = window_ids[:, center]                     # [N]
        self.neighbour_ids = torch.cat(
            [window_ids[:, :center], window_ids[:, center + 1:]], dim=1,
        )                                                           # [N, width - 1]
        # Every question and its answer, built once, one row per example.
        self.inputs, self.targets = self.make_pairs(self.center_ids, self.neighbour_ids)

    @abstractmethod
    def make_pairs(self, center_ids: torch.Tensor, neighbour_ids: torch.Tensor):
        # Return (inputs, targets), one row per training example.
        raise NotImplementedError("A word objective must define its input/answer pairs.")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


class CBOWDataset(WindowDataset):
    # Neighbours are the inputs; the hidden center word is the answer.
    def make_pairs(self, center_ids, neighbour_ids):
        return neighbour_ids, center_ids


class SkipGramDataset(WindowDataset):
    # The center is the input; each neighbour becomes its own answer.
    def make_pairs(self, center_ids, neighbour_ids):
        # Flatten neighbours row by row; repeat each center beside its own answers.
        # [30] and [10, 20, 40, 50] become four aligned center/answer pairs.
        inputs = center_ids.repeat_interleave(neighbour_ids.shape[1])
        return inputs, neighbour_ids.flatten()


def prepare_sequence_data(
    window_ids: torch.Tensor, bos_id: int, eos_id: int, source_width: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if source_width is None:
        validate_window_ids(window_ids)
        source_width = window_ids.shape[1] // 2 + 1
    else:
        if not isinstance(window_ids, torch.Tensor):
            raise TypeError("Word windows must be a tensor of IDs.")
        if window_ids.ndim != 2 or len(window_ids) == 0:
            raise ValueError("Sequence windows need a nonempty example and word dimension.")
        if window_ids.dtype != torch.long:
            raise TypeError("Word windows must use torch.long IDs.")
        if bool((window_ids < 0).any()):
            raise ValueError("Word windows must contain nonnegative IDs.")
        if not isinstance(source_width, int) or not 1 <= source_width < window_ids.shape[1]:
            raise ValueError("source_width must leave at least one source and one continuation word.")
    if bos_id < 0 or eos_id < 0 or bos_id == eos_id:
        raise ValueError("Start and stop markers need distinct nonnegative IDs.")
    sources = window_ids[:, :source_width]
    continuations = window_ids[:, source_width:]
    targets = torch.cat([
        torch.full((len(window_ids), 1), bos_id, dtype=torch.long, device=window_ids.device),
        continuations,
        torch.full((len(window_ids), 1), eos_id, dtype=torch.long, device=window_ids.device),
    ], dim=1)
    return sources, targets
