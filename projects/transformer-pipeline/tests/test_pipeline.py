import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from config import Config, parse_args, with_model_from
from data_loaders.text_data_loader.text_file_dataset import TextFileDataset
from data_loaders.text_loader.common_pile_corpus_loader import CommonPileCorpusLoader
from eval.eval import evaluate
from main import main
from transformer_llm.encoder_decoder_transformer import EncoderDecoderTransformerLM

PROJECT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def write_json(self, folder, values):
        path = Path(folder) / 'settings.json'
        path.write_text(json.dumps(values), encoding='utf-8')
        return str(path)

    def test_example_config_file_lists_exactly_the_defaults(self):
        shipped = json.loads((PROJECT / 'configs' / 'default.json').read_text(encoding='utf-8'))
        self.assertEqual(shipped, asdict(Config()))

    def test_flags_beat_the_file_and_the_file_beats_the_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_json(folder, {'batch_size': 4, 'd_model': 32})
            stage, config = parse_args(['train', '--config', path, '--batch-size', '8'])

        self.assertEqual(stage, 'train')
        self.assertEqual(config.batch_size, 8)                      # the flag wins over the file
        self.assertEqual(config.d_model, 32)                        # the file wins over the default
        self.assertEqual(config.num_epochs, Config().num_epochs)    # untouched settings keep the default

    def test_flags_keep_the_type_of_their_setting(self):
        _, config = parse_args(['infer', '--learning-rate', '0.01', '--top-k', '5', '--corpus-dir', 'my_texts', '--dropout', '0.2'])

        self.assertEqual((config.learning_rate, config.top_k, config.corpus_dir, config.dropout), (0.01, 5, 'my_texts', 0.2))

    def test_a_misspelled_setting_in_the_file_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_json(folder, {'batchsize': 4})
            with self.assertRaisesRegex(ValueError, 'batchsize'):
                parse_args(['train', '--config', path])

    def test_a_checkpoint_decides_the_model_shape_but_not_the_run_settings(self):
        saved = Config(d_model=128, n_heads=8, tokenizer_name='some/tokenizer', batch_size=1)
        merged = with_model_from(Config(d_model=16, batch_size=32), saved)

        self.assertEqual((merged.d_model, merged.n_heads, merged.tokenizer_name), (128, 8, 'some/tokenizer'))
        self.assertEqual(merged.batch_size, 32)


class DataTests(unittest.TestCase):
    def test_files_can_be_read_in_order_without_shuffling(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, lines in [('a.txt', 'one\n\ntwo\n'), ('b.txt', 'three\n')]:
                paths.append(Path(folder) / name)
                paths[-1].write_text(lines, encoding='utf-8')

            self.assertEqual(list(TextFileDataset(paths)), ['one', 'two', 'three'])  # blank lines are skipped

    def test_shuffling_is_repeatable_for_the_same_seed(self):
        paths = [Path(f'{index}.txt') for index in range(8)]

        first = TextFileDataset(paths, shuffle=True, seed=3).paths
        second = TextFileDataset(paths, shuffle=True, seed=3).paths
        other = TextFileDataset(paths, shuffle=True, seed=4).paths

        self.assertEqual(first, second)
        self.assertNotEqual(first, other)

    def test_a_folder_of_your_own_text_files_is_used_without_downloading(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'mine.txt').write_text('some text', encoding='utf-8')
            loader = CommonPileCorpusLoader(corpus_dir=folder)

            with patch('data_loaders.text_loader.common_pile_corpus_loader.load_dataset',
                       side_effect=AssertionError('should not download')):
                self.assertEqual(loader.download_corpus(), folder)

    def test_an_empty_folder_without_a_dataset_name_says_what_to_do(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, 'dataset_name'):
                CommonPileCorpusLoader(dataset_name='', corpus_dir=folder).download_corpus()


class EvaluateTests(unittest.TestCase):
    def test_padding_slots_do_not_count_towards_loss_or_accuracy(self):
        torch.manual_seed(0)
        model = EncoderDecoderTransformerLM(vocab_size=11, d_model=8, n_heads=2, num_encoder_layers=1, num_decoder_layers=1)
        batch = {
            'input_ids': torch.tensor([[1, 2, 0]]), 'attention_mask': torch.tensor([[1, 1, 0]]),
            'decoder_input_ids': torch.tensor([[0, 5, 6, 0]]), 'labels': torch.tensor([[5, 6, 7, 0]]),
        }
        model.eval()
        with torch.no_grad():
            predicted = model(batch['input_ids'], batch['decoder_input_ids'],
                              batch['attention_mask'].bool()[:, None, None, :]).argmax(dim=-1)[0]

        metrics = evaluate(model, [batch], vocab_size=11, ignore_index=0)

        self.assertEqual(set(metrics), {'loss', 'accuracy'})
        self.assertTrue(0 < metrics['loss'] < 20)
        expected = (predicted[:3] == torch.tensor([5, 6, 7])).float().mean().item()  # only the 3 real tokens count
        self.assertAlmostEqual(metrics['accuracy'], expected, places=6)

    def test_an_empty_loader_is_reported(self):
        model = EncoderDecoderTransformerLM(vocab_size=11, d_model=8, n_heads=2, num_encoder_layers=1, num_decoder_layers=1)
        with self.assertRaisesRegex(ValueError, 'no batches'):
            evaluate(model, [], vocab_size=11, ignore_index=0)


class PipelineTests(unittest.TestCase):
    def make_tokenizer(self):
        vocabulary = {'<pad>': 0, 'hello': 1, 'world': 2, 'good': 3, 'bye': 4, '<unk>': 5, '</s>': 6, 'extra': 7}
        backend = Tokenizer(WordLevel(vocabulary, unk_token='<unk>'))
        backend.pre_tokenizer = WhitespaceSplit()
        return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>', unk_token='<unk>', eos_token='</s>')

    def test_train_eval_and_infer_stages_run_one_after_another_from_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus, runs = Path(folder) / 'texts', Path(folder) / 'runs'
            corpus.mkdir()
            for name in ('a', 'b', 'c'):
                (corpus / f'{name}.txt').write_text('hello world good bye extra hello world good\n' * 6, encoding='utf-8')
            shared = ['--corpus-dir', str(corpus), '--output-dir', str(runs), '--source-len', '4', '--target-len', '4',
                      '--batch-size', '2', '--device', 'cpu']
            small_model = ['--d-model', '8', '--n-heads', '2', '--num-encoder-layers', '1', '--num-decoder-layers', '1']

            with patch('data_loaders.tokenizer.t5_corpus_tokenizer.AutoTokenizer.from_pretrained',
                       return_value=self.make_tokenizer()):
                with redirect_stdout(io.StringIO()) as train_output:
                    main(['train', '--num-epochs', '2', '--log-every', '100'] + shared + small_model)
                self.assertTrue((runs / 'last.pt').exists() and (runs / 'best.pt').exists())
                self.assertFalse(list(runs.glob('*.tmp')))  # saving leaves no half-written files behind
                self.assertIn('validation loss', train_output.getvalue())

                with redirect_stdout(io.StringIO()):
                    main(['eval'] + shared)  # no model flags: the shape comes from the checkpoint
                metrics = json.loads((runs / 'metrics.json').read_text(encoding='utf-8'))
                self.assertTrue(0 < metrics['loss'] < 20 and 0 <= metrics['accuracy'] <= 1)

                with redirect_stdout(io.StringIO()) as infer_output:
                    main(['infer', '--output-dir', str(runs), '--checkpoint', 'last', '--prompt', 'hello world',
                          '--new-tokens', '3', '--top-k', '2'])
                self.assertIn('Loaded last.pt (epoch 2)', infer_output.getvalue())
                self.assertEqual(infer_output.getvalue().count('\n'), 2)  # the "Loaded" line and one generated line

                with self.assertRaisesRegex(FileNotFoundError, 'train stage'):
                    main(['infer', '--output-dir', str(Path(folder) / 'nothing-here')])


if __name__ == '__main__':
    unittest.main()
