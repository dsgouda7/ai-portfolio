import io
import math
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
        self.model.eval()  # dropout makes train-mode scores random, so compare with it switched off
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


class TransformerDropoutTests(unittest.TestCase):
    def build(self, dropout):
        torch.manual_seed(7)
        return EncoderDecoderTransformerLM(
            vocab_size=11, d_model=8, n_heads=2, num_encoder_layers=1, num_decoder_layers=1, dropout=dropout,
        )

    def setUp(self):
        self.batch = {
            'input_ids': torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]]),
            'attention_mask': torch.ones(2, 4, dtype=torch.long),
            'decoder_input_ids': torch.tensor([[0, 5, 6], [0, 7, 8]]),
        }

    def test_training_flips_fresh_coins_each_call_but_eval_does_not(self):
        model = self.build(0.3)

        model.train()
        self.assertFalse(torch.equal(scores_for(model, self.batch), scores_for(model, self.batch)))

        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(scores_for(model, self.batch), scores_for(model, self.batch))

    def test_eval_mode_gives_the_same_scores_as_a_model_without_dropout(self):
        with_dropout, without = self.build(0.3), self.build(0.0)
        without.load_state_dict(with_dropout.state_dict())
        with_dropout.eval()
        without.eval()

        with torch.no_grad():
            torch.testing.assert_close(scores_for(with_dropout, self.batch), scores_for(without, self.batch))

    def test_a_dropout_of_zero_is_deterministic_in_training_too(self):
        model = self.build(0.0)
        model.train()

        torch.testing.assert_close(scores_for(model, self.batch), scores_for(model, self.batch))

    def test_dropout_must_be_at_least_zero_and_below_one(self):
        for bad in (-0.1, 1.0):
            with self.assertRaises(ValueError):
                self.build(bad)


class TransformerInitializationTests(unittest.TestCase):
    VOCAB, D_MODEL = 2000, 64

    def setUp(self):
        torch.manual_seed(7)
        self.model = EncoderDecoderTransformerLM(
            vocab_size=self.VOCAB,
            d_model=self.D_MODEL,
            n_heads=4,
            num_encoder_layers=1,
            num_decoder_layers=1,
        )

    def test_linear_layers_start_from_xavier_and_the_word_table_keeps_its_own_start(self):
        # Xavier spread for a 64 -> 2000 head is sqrt(2 / (64 + 2000)); PyTorch's default would be over twice as big
        expected_std = (2 / (self.D_MODEL + self.VOCAB)) ** 0.5
        self.assertAlmostEqual(self.model.output_proj.weight.std().item() / expected_std, 1.0, delta=0.05)

        # a 64 -> 64 layer reaches up to sqrt(6 / 128), past the +-1/8 limit of PyTorch's default
        q_weight = self.model.encoder_layers[0].self_attn.q_proj.weight
        self.assertGreater(q_weight.abs().max().item(), 1 / self.D_MODEL ** 0.5)

        # the embedding table is untouched: PyTorch draws it with a spread of 1
        self.assertAlmostEqual(self.model.token_emb.weight.std().item(), 1.0, delta=0.05)

    def test_untrained_loss_starts_close_to_chance(self):
        batch = {
            'input_ids': torch.randint(1, self.VOCAB, (8, 32)),
            'attention_mask': torch.ones(8, 32, dtype=torch.long),
            'decoder_input_ids': torch.randint(1, self.VOCAB, (8, 32)),
        }
        labels = torch.randint(1, self.VOCAB, (8, 32))

        self.model.eval()  # dropout off: we are only looking at where the untrained scores start
        with torch.no_grad():
            loss = loss_for(scores_for(self.model, batch), labels, self.VOCAB, -100)

        # with nothing learned, every word should be equally likely: loss = ln(vocabulary size)
        # (Xavier starts about 0.03 above chance here; PyTorch's default head would start about 0.11 above)
        self.assertAlmostEqual(loss.item(), math.log(self.VOCAB), delta=0.06)


if __name__ == '__main__':
    unittest.main()
