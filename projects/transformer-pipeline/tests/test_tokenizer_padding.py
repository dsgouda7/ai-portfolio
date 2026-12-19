import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from config import Config
from data_loaders.text_data_loader.encoder_decoder_dataset_builder import (
    EncoderDecoderDatasetBuilder,
)


class TokenizerPaddingTests(unittest.TestCase):
    def make_tokenizer(self, pad_token='[PAD]', pad_id=7, legacy_alias=False):
        tokens = ['zero', 'one', 'two', 'three', 'four', 'five', '<unk>']
        token_ids = [index for index in range(8) if index != pad_id]
        vocabulary = dict(zip(tokens, token_ids))
        vocabulary[pad_token] = pad_id
        if legacy_alias:
            vocabulary['<pad>'] = 8

        backend = Tokenizer(WordLevel(vocabulary, unk_token='<unk>'))
        backend.pre_tokenizer = WhitespaceSplit()
        return PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token=pad_token,
            unk_token='<unk>',
        )

    def make_builder(self, tokenizer):
        with patch(
            'data_loaders.tokenizer.t5_corpus_tokenizer.AutoTokenizer.from_pretrained',
            return_value=tokenizer,
        ):
            return EncoderDecoderDatasetBuilder(Config(source_len=4, target_len=3))

    def test_uses_active_padding_token_not_literal_vocabulary_key(self):
        for legacy_alias in (False, True):
            with self.subTest(legacy_alias=legacy_alias):
                tokenizer = self.make_tokenizer(legacy_alias=legacy_alias)
                builder = self.make_builder(tokenizer)
                batch = builder.collate_batch(
                    ['zero one two three four five', 'one zero']
                )

                torch.testing.assert_close(
                    batch['input_ids'],
                    torch.tensor([[0, 1, 2, 7], [1, 7, 7, 7]]),
                )
                torch.testing.assert_close(
                    batch['decoder_input_ids'],
                    torch.tensor([[7, 3, 4], [7, 0, 7]]),
                )
                torch.testing.assert_close(
                    batch['labels'],
                    torch.tensor([[3, 4, 5], [0, 7, 7]]),  # padded label slots hold the pad ID, which the loss skips
                )

    def test_zero_padding_id_remains_valid(self):
        builder = self.make_builder(self.make_tokenizer('<pad>', 0))
        batch = builder.collate_batch(
            ['zero one two three four five', 'one zero']
        )

        torch.testing.assert_close(
            batch['input_ids'],
            torch.tensor([[1, 2, 3, 0], [2, 0, 0, 0]]),
        )
        torch.testing.assert_close(
            batch['decoder_input_ids'],
            torch.tensor([[0, 4, 5], [0, 1, 0]]),
        )

    def test_missing_padding_token_is_rejected_during_initialization(self):
        tokenizer = self.make_tokenizer()
        tokenizer.pad_token = None

        with self.assertRaisesRegex(ValueError, 'must define a padding token'):
            self.make_builder(tokenizer)


if __name__ == '__main__':
    unittest.main()
