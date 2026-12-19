from pathlib import Path
from typing import Iterator
from datasets import load_dataset
import torch
from torch.utils.data import IterableDataset

class TextFileDataset(IterableDataset[str]):
    def __init__(self, paths: list[Path], buffer_size = 32, shuffle: bool = False, seed: int = 7):
        self.paths = paths
        self.shuffle = shuffle
        self.buffer_size = buffer_size
        self.seed = seed
        if shuffle:
            order = torch.randperm(
                len(paths),
                generator=torch.Generator().manual_seed(seed),
            ).tolist()
            self.paths = [self.paths[index] for index in order]


    def __iter__(self) -> Iterator[str]:
        stream = load_dataset(
            'text',
            data_files=[str(path) for path in self.paths],
            split='train',
            streaming=True,
            sample_by='line',
        )

        if self.shuffle:
            stream = stream.shuffle(seed=self.seed, buffer_size=self.buffer_size)

        # record indicates a single line of text from the dataset
        # stream automatically splits the text files into individual lines
        for record in stream:
            text = record['text']
            if text.strip(): # only yield non-empty lines
                yield text
