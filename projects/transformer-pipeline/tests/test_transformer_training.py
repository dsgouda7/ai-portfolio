import io
import unittest
from contextlib import redirect_stdout

import torch

from transformer_llm.encoder_decoder_transformer import (
    EncoderDecoderTransformerLM,
    loss_for,
    scores_for,
)
from train.train import TransformerTrainer


class TransformerTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(7)
        self.model = EncoderDecoderTransformerLM(
            vocab_size=11,
            d_model=8,
            n_heads=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
        )
        self.batch = {
            'input_ids': torch.tensor([[1, 2, 0, 0], [2, 3, 4, 0]]),
            'attention_mask': torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]]),
            'decoder_input_ids': torch.tensor([[0, 5, 6], [0, 7, 0]]),
            'labels': torch.tensor([[5, 6, 7], [7, -100, -100]]),
        }

    def test_forward_returns_vocabulary_logits_and_backpropagates(self):
        scores = scores_for(self.model, self.batch)
        self.assertEqual(tuple(scores.shape), (2, 3, 11))

        loss = loss_for(scores, self.batch['labels'], 11, -100)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(self.model.output_proj.weight.grad)
        self.assertTrue(torch.isfinite(self.model.output_proj.weight.grad).all().item())
        self.assertIsNotNone(self.model.encoder_layers[0].self_attn.q_proj.weight.grad)

    def test_decoder_does_not_attend_to_future_tokens(self):
        self.model.eval()
        changed_batch = {
            key: value.clone() for key, value in self.batch.items()
        }
        changed_batch['decoder_input_ids'][:, -1] = 9

        with torch.no_grad():
            original = scores_for(self.model, self.batch)
            changed = scores_for(self.model, changed_batch)

        torch.testing.assert_close(original[:, :-1], changed[:, :-1])
        self.assertFalse(torch.equal(original[:, -1], changed[:, -1]))

    def test_decode_returns_the_same_vocabulary_logits_as_forward(self):
        source_mask = self.batch['attention_mask'].bool().unsqueeze(1).unsqueeze(1)
        memory = self.model.encode(self.batch['input_ids'], source_mask)
        decoded = self.model.decode(
            self.batch['decoder_input_ids'], memory, cross_mask=source_mask
        )

        self.assertEqual(tuple(decoded.shape), (2, 3, 11))
        torch.testing.assert_close(decoded, scores_for(self.model, self.batch))

    def test_masked_source_tokens_do_not_change_predictions(self):
        self.model.eval()
        changed_batch = {
            key: value.clone() for key, value in self.batch.items()
        }
        changed_batch['input_ids'][self.batch['attention_mask'].eq(0)] = 9

        with torch.no_grad():
            original = scores_for(self.model, self.batch)
            changed = scores_for(self.model, changed_batch)

        torch.testing.assert_close(original, changed)

    def test_training_revisits_data_each_epoch_and_updates_weights(self):
        batch = self.batch

        class EpochBatches:
            def __init__(self):
                self.iterations = 0

            def __iter__(self):
                self.iterations += 1
                yield batch

        batches = EpochBatches()
        before = self.model.output_proj.weight.detach().clone()
        self.model.eval()
        with redirect_stdout(io.StringIO()):
            TransformerTrainer(self.model, 11, -100, num_epochs=2).train(batches)

        self.assertEqual(batches.iterations, 2)
        self.assertTrue(self.model.training)
        self.assertFalse(torch.equal(before, self.model.output_proj.weight))
        self.assertTrue(torch.isfinite(self.model.output_proj.weight).all().item())


if __name__ == '__main__':
    unittest.main()
