import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from inference.infer import TransformerInfer
from transformer_llm.encoder_decoder_transformer import EncoderDecoderTransformerLM


class PredictableModel(EncoderDecoderTransformerLM):
    def __init__(self):
        super().__init__(
            vocab_size=8, d_model=8, n_heads=2,
            num_encoder_layers=0, num_decoder_layers=0,
        )
        self.encode_calls = 0

    def encode(self, src_ids, src_mask=None):
        self.encode_calls += 1
        return super().encode(src_ids, src_mask)

    def decode(self, tgt_ids, encoder_output, tgt_mask=None, cross_mask=None):
        batch_size, length = tgt_ids.shape
        scores = self.output_proj.weight.new_full((batch_size, length, 8), -10)
        next_id = 2 if length == 1 else 6
        scores[:, -1, next_id] = 10
        return scores


class TransformerInferenceTests(unittest.TestCase):
    def setUp(self):
        vocabulary = {
            '<pad>': 0, 'hello': 1, 'world': 2, 'good': 3,
            'bye': 4, '<unk>': 5, '</s>': 6, 'extra': 7,
        }
        backend = Tokenizer(WordLevel(vocabulary, unk_token='<unk>'))
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token='<pad>',
            unk_token='<unk>', eos_token='</s>',
        )
        self.model = PredictableModel()

    def test_greedy_generation_stops_at_eos_and_reuses_encoder_memory(self):
        infer = TransformerInfer(self.model, self.tokenizer, bos_token_id=0)

        self.assertEqual(infer.generate([1], new_tokens=5), 'world')
        self.assertEqual(self.model.encode_calls, 1)
        self.assertFalse(self.model.training)

    def test_top_k_one_samples_scalar_token_ids(self):
        infer = TransformerInfer(
            self.model, self.tokenizer, bos_token_id=0, top_k=1
        )

        self.assertEqual(infer.generate([1], new_tokens=5), 'world')

    def test_invalid_generation_settings_are_reported(self):
        with self.assertRaisesRegex(ValueError, 'start token'):
            TransformerInfer(self.model, self.tokenizer)
        for top_k in (0, 9):
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, 'top_k'):
                    TransformerInfer(
                        self.model, self.tokenizer,
                        bos_token_id=0, top_k=top_k,
                    )

        infer = TransformerInfer(self.model, self.tokenizer, bos_token_id=0)
        with self.assertRaisesRegex(ValueError, 'Source token'):
            infer.generate([], new_tokens=1)
        with self.assertRaisesRegex(ValueError, 'new_tokens'):
            infer.generate([1], new_tokens=-1)


if __name__ == '__main__':
    unittest.main()
