from config import Config
from data_loaders.text_loader.common_pile_corpus_loader import CommonPileCorpusLoader
from data_loaders.tokenizer.t5_corpus_tokenizer import T5CorpusTokenizer
from abc import abstractmethod, ABC
from data_loaders.text_data_loader.text_file_dataset import TextFileDataset
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorForSeq2Seq
from pathlib import Path

class TextDatasetBuilder(ABC):

    def __init__(self, config: Config | None = None):
        # every setting (corpus folder, tokenizer, lengths, batch size, ...) comes from the config
        self.config = config or Config()
        if self.config.source_len <= 0 or self.config.target_len <= 0:
            raise ValueError("source_len and target_len must be positive integers.")

        self.corpus_loader = CommonPileCorpusLoader(
            dataset_name=self.config.dataset_name,
            corpus_dir=self.config.corpus_dir,
            max_files=self.config.max_files,
            min_char_length=self.config.min_char_length,
        )
        self.source_len = self.config.source_len
        self.target_len = self.config.target_len

        self.tokenizer = T5CorpusTokenizer(self.config.tokenizer_name)
        pad_token_id = self.tokenizer.tokenizer.pad_token_id
        # ensure the tokenizer has a padding token defined
        if pad_token_id is None:
            raise ValueError("The tokenizer must define a padding token.")
        
        self.pad_token_id = pad_token_id

        # initialize the sequence-to-sequence collator with the tokenizer and padding settings
        # this collator will handle padding and label padding for sequence-to-sequence tasks
        self.seq2seq_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer.tokenizer,
            model=None,
            padding=True,
            label_pad_token_id=self.pad_token_id,
            return_tensors='pt',
        )

    def load_dataset(self) -> tuple[DataLoader, DataLoader]:
        batch_size = self.config.batch_size
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if not 0 < self.config.val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1.")

        # download corpus
        corpus_dir = self.corpus_loader.download_corpus()

        paths = sorted(Path(corpus_dir).glob('*.txt'))
        if not paths or len(paths) < 2:
            raise ValueError(f"We need at least 2 files in the corpus directory for a train/validation split: {corpus_dir}")

        # split the files into training and validation sets
        val_size = max(1, int(len(paths) * self.config.val_fraction))
        seed = self.config.seed
        train_dataset = TextFileDataset(paths[val_size:], shuffle=True, seed=seed)
        val_dataset = TextFileDataset(paths[:val_size], shuffle=True, seed=seed)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            drop_last=True,
            collate_fn=self.collate_batch,
        )
    
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            drop_last=True,
            collate_fn=self.collate_batch,
        )

        return train_loader, val_loader

    @abstractmethod
    def collate_batch(self, texts: list[str]) -> dict[str, torch.Tensor]:
        raise NotImplementedError("Dataset builders must implement collate_batch().")
