import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from config import Config, parse_args
from train.checkpoint import load_checkpoint, save_checkpoint
from train.train import TransformerTrainer
from transformer_llm.encoder_decoder_transformer import EncoderDecoderTransformerLM


def make_model():
    return EncoderDecoderTransformerLM(vocab_size=11, d_model=8, n_heads=2, num_encoder_layers=1, num_decoder_layers=1)


BATCH = {
    'input_ids': torch.tensor([[1, 2, 0, 0], [2, 3, 4, 0]]),
    'attention_mask': torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]]),
    'decoder_input_ids': torch.tensor([[0, 5, 6], [0, 7, 0]]),
    'labels': torch.tensor([[5, 6, 7], [7, 0, 0]]),
}


class Batches:
    """A loader that counts how many epochs have started."""
    def __init__(self):
        self.epochs = 0

    def __iter__(self):
        self.epochs += 1
        yield BATCH


def run(trainer, *args, **kwargs):
    with redirect_stdout(io.StringIO()):
        trainer.train(*args, **kwargs)


class CheckpointFileTests(unittest.TestCase):
    def test_everything_needed_to_continue_survives_a_save_and_load(self):
        torch.manual_seed(0)
        model = make_model()
        optimizer = torch.optim.AdamW(model.parameters())
        model(BATCH['input_ids'], BATCH['decoder_input_ids']).sum().backward()
        optimizer.step()  # gives the optimizer some state to save

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'run' / 'last.pt'  # the folder does not exist yet
            save_checkpoint(path, model, Config(d_model=8), optimizer, epoch=3, best_val_loss=2.5)
            saved = load_checkpoint(path)
            leftovers = list(path.parent.glob('*.tmp'))

        self.assertEqual((saved['epoch'], saved['best_val_loss']), (3, 2.5))
        self.assertEqual(saved['config'], Config(d_model=8))
        self.assertEqual(saved['model_state'].keys(), model.state_dict().keys())
        for name, weights in model.state_dict().items():
            torch.testing.assert_close(saved['model_state'][name], weights)
        self.assertEqual(len(saved['optimizer_state']['state']), len(optimizer.state_dict()['state']))
        self.assertEqual(leftovers, [])

    def test_a_failed_save_keeps_the_previous_checkpoint(self):
        model = make_model()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'last.pt'
            save_checkpoint(path, model, Config(), epoch=1)
            with patch('train.checkpoint.torch.save', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    save_checkpoint(path, model, Config(), epoch=2)

            self.assertEqual(load_checkpoint(path)['epoch'], 1)  # still the earlier, complete file


class TrainerCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = make_model()

    def trainer(self, folder, epochs, save_every=1):
        return TransformerTrainer(self.model, 11, 0, num_epochs=epochs, config=Config(d_model=8, n_heads=2),
                                  checkpoint_dir=folder, save_every=save_every, log_every=100)

    def test_best_is_kept_from_the_epoch_with_the_lowest_validation_loss(self):
        losses = iter([3.0, 2.0, 2.5])  # the model gets worse in epoch 3
        scores = lambda *_: {'loss': next(losses), 'accuracy': 0.1}
        with tempfile.TemporaryDirectory() as folder:
            with patch('train.train.evaluate', side_effect=scores):
                run(self.trainer(folder, 3), [BATCH], val_loader=[BATCH])
            best, last = load_checkpoint(Path(folder) / 'best.pt'), load_checkpoint(Path(folder) / 'last.pt')

        self.assertEqual((best['epoch'], best['best_val_loss']), (2, 2.0))  # written after epoch 2, not overwritten by epoch 3
        self.assertEqual((last['epoch'], last['best_val_loss']), (3, 2.0))

    def test_last_is_written_every_few_epochs_and_always_at_the_end(self):
        with tempfile.TemporaryDirectory() as folder, patch('train.train.save_checkpoint') as save:
            run(self.trainer(folder, 4, save_every=3), [BATCH])

        self.assertEqual([(call.args[0].name, call.args[4]) for call in save.call_args_list],
                         [('last.pt', 3), ('last.pt', 4)])  # after epoch 3, then the final epoch 4

    def test_without_a_checkpoint_folder_nothing_is_written(self):
        with patch('train.train.save_checkpoint') as save:
            run(TransformerTrainer(self.model, 11, 0, num_epochs=1), [BATCH])

        save.assert_not_called()

    def test_saving_needs_a_config(self):
        with self.assertRaisesRegex(ValueError, 'config'):
            TransformerTrainer(self.model, 11, 0, num_epochs=1, checkpoint_dir='somewhere')

    def test_resuming_continues_from_the_saved_epoch_with_the_saved_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            run(self.trainer(folder, 2), [BATCH])
            after_two_epochs = {name: tensor.clone() for name, tensor in self.model.state_dict().items()}

            self.model = make_model()  # a brand new model, as in a fresh process
            batches = Batches()
            with redirect_stdout(io.StringIO()) as output:
                self.trainer(folder, 3).train(batches, resume=True)
            saved = load_checkpoint(Path(folder) / 'last.pt')

        self.assertIn('Resuming after epoch 2 of 3', output.getvalue())
        self.assertEqual(batches.epochs, 1)  # only the third epoch was run
        self.assertEqual(saved['epoch'], 3)
        self.assertFalse(torch.equal(saved['model_state']['output_proj.weight'], after_two_epochs['output_proj.weight']))

    def test_resuming_restores_the_weights_before_training_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            run(self.trainer(folder, 1), [BATCH])
            saved_weights = self.model.state_dict()['output_proj.weight'].clone()

            self.model = make_model()
            self.assertFalse(torch.equal(self.model.output_proj.weight, saved_weights))  # a different starting point
            with redirect_stdout(io.StringIO()):
                self.trainer(folder, 1).train(Batches(), resume=True)  # already finished: loads, then runs no epochs

        torch.testing.assert_close(self.model.output_proj.weight, saved_weights)

    def test_resuming_with_nothing_saved_says_so(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, 'Nothing to resume'):
                self.trainer(folder, 2).train([BATCH], resume=True)


class PersistenceSettingTests(unittest.TestCase):
    def test_on_off_settings_have_a_flag_for_each_direction(self):
        self.assertFalse(parse_args(['train'])[1].resume)
        self.assertTrue(parse_args(['train', '--resume'])[1].resume)
        self.assertFalse(parse_args(['train', '--no-resume'])[1].resume)

    def test_eval_and_infer_load_the_best_checkpoint_unless_told_otherwise(self):
        self.assertEqual(parse_args(['eval'])[1].checkpoint, 'best')
        self.assertEqual(parse_args(['eval', '--checkpoint', 'last'])[1].checkpoint, 'last')


if __name__ == '__main__':
    unittest.main()
