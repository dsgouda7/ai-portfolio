# Transformer Pipeline

**Can a hand-written encoder-decoder Transformer be trained, evaluated and queried through a small, configurable pipeline, with every stage runnable on its own?**

An encoder-decoder language model with rotary position embeddings (RoPE), written from plain PyTorch layers, plus the data, training, evaluation and inference code around it. It grew out of Part 2 of the [Transformers learning track](../../learning/04-transformers/02-complete-transformer-block.ipynb) and keeps that notebook's code style: small functions and classes you can read top to bottom.

`PyTorch` `Transformer` `RoPE` `Hugging Face tokenizers` `Config-driven stages`

## Evidence status

- **Locally validated:** `python -m unittest discover -s tests -q` (40 tests, CPU, offline) covers the model, its starting weights and dropout, the data builder, training, evaluation, inference, the config rules, checkpoint saving and resuming, and a train, eval and infer run through a checkpoint.
- **Locally validated, with network:** one run with the real T5 tokenizer and the default corpus (3 downloaded documents) trained 2 epochs, was stopped, resumed to 3 epochs in a new process, and was evaluated from both checkpoints. Its loss (about 10.2) shows only that the pipeline runs. It is not a quality result.
- **Not done:** training on a corpus large enough to produce useful text, GPU runs, or a container image.

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# every stage reads the same settings; flags override the config file, which overrides the defaults
python main.py train --config configs/default.json --batch-size 8 --num-epochs 5
python main.py train --config configs/default.json --batch-size 8 --num-epochs 10 --resume   # carry on from epoch 5
python main.py eval  --output-dir ./runs/default
python main.py infer --output-dir ./runs/default --prompt "The history of the city" --top-k 5
python main.py all   --batch-size 8          # train, then evaluate the saved checkpoint
```

| Stage | Reads | Writes |
|---|---|---|
| `train` | the corpus (and `last.pt` with `--resume`) | `<output_dir>/last.pt` and `<output_dir>/best.pt` |
| `eval` | the checkpoint and the corpus | `<output_dir>/metrics.json` (`loss`, `accuracy` on the held-back files) |
| `infer` | the checkpoint | the generated text on standard output |

`eval` and `infer` take the model's shape (sizes and tokenizer) from the checkpoint, so you only pass what is different about this run.

## Saving and resuming

Training saves two files in `output_dir`:

| File | When it is written | What it is for |
|---|---|---|
| `last.pt` | every `save_every` epochs, and always after the final epoch | resuming. It holds the weights, the optimizer state, the finished-epoch count and the best validation loss so far |
| `best.pt` | whenever the validation loss beats every earlier epoch | the model to use. Later epochs that overfit do not overwrite it |

- **Resume:** run the same command with `--resume` and a larger `--num-epochs`. Training loads `last.pt` and runs only the remaining epochs.
- **Choose what to load:** `eval` and `infer` load `best.pt` by default. Use `--checkpoint last` for the latest state.
- **Safe writes:** a checkpoint is written to a temporary file and renamed over the old one, so a crash in the middle of saving leaves the previous file intact.
- **Size:** each file includes the optimizer state, so it is roughly three times the size of the weights alone.

## Settings

All settings live in [config.py](config.py). Every one is also a command-line flag (`batch_size` becomes `--batch-size`), and [configs/default.json](configs/default.json) lists them all with their defaults. A test keeps that file equal to the code.

| Group | Settings |
|---|---|
| Data | `corpus_dir`, `dataset_name`, `max_files`, `min_char_length`, `val_fraction` |
| Tokenizer and examples | `tokenizer_name`, `source_len`, `target_len`, `batch_size` |
| Model | `d_model`, `n_heads`, `num_encoder_layers`, `num_decoder_layers`, `dropout` |
| Training | `num_epochs`, `learning_rate`, `log_every`, `seed` |
| Saving | `save_every`, `resume`, `checkpoint` (`best` or `last`, for eval and infer) |
| Inference | `prompt`, `new_tokens`, `top_k` (0 means greedy) |
| Outputs | `output_dir`, `device` (`auto`, `cpu`, `cuda`) |

**Use your own text.** Put `.txt` files in `corpus_dir` (at least two, so one can be held back). A folder that already holds `.txt` files is never downloaded into. If the folder is empty and `dataset_name` is empty too, you get an error that says what to add.

**Use another tokenizer.** Set `tokenizer_name` to any Hugging Face seq2seq tokenizer that defines a pad token, for example `google/flan-t5-small`. The decoder starts from the pad token, which is the T5 convention, so tokenizers that expect a different start token need a code change.

## Starting weights

Every `nn.Linear` layer in the model starts from Xavier (`nn.init.xavier_uniform_`) instead of PyTorch's default, set in `EncoderDecoderTransformerLM._init_weights`. The word table keeps PyTorch's own start. The reason is the output head: with a 32,000-word vocabulary, Xavier gives it a small spread, so an untrained model starts at chance, about `ln(vocabulary size)`, instead of a little above it. The [Part 2 notebook](../../learning/04-transformers/02-complete-transformer-block.ipynb) (Section 5) explains why and measures it. The same notebook found that, over 9 training epochs on a small book, Xavier ended slightly behind the default. This is a starting-point choice, not a promise of a better model. Checkpoints saved by an earlier version still load, because only the starting values changed, not the layers.

## Dropout

One setting, `dropout` (default `0.1`; `0` turns it off), gives every number in three places that chance of being switched to zero while training: the word rows before the first layer, each encoder and decoder sub-layer's update before it is added to the row, and the attention weights. It only works in training. The trainer calls `model.train()` at the start of every epoch, and evaluation and generation call `model.eval()`. `F.scaled_dot_product_attention` knows nothing about `eval()`, so `RopeAttention` passes the real `dropout_p` only while `self.training` is true. The training loss in the logs is measured with dropout on, so it reads a little higher than the validation loss would at the same point.

The [Part 5 notebook](../../learning/04-transformers/05-encoder-decoder-and-cross-attention.ipynb) (Section 3.6) compared `0`, `0.1` and `0.2` on short Wikipedia paragraphs. With no dropout the held-back loss bottomed out at epoch 7 and then climbed; with dropout it kept improving through epoch 10. That is one small run, so treat `0.1` as a starting point, not a tuned value. `dropout` does not change the model's weights, so `eval` and `infer` do not need it from the checkpoint, and checkpoints saved before the setting existed still load.

## Layout

```text
main.py                 command-line entry point: train, eval, infer, all
config.py               every setting, the JSON file and the flags
configs/default.json    the defaults, written out
data_loaders/           corpus download, tokenizer, line streaming, batches
transformer_llm/        RoPE attention, feed-forward, encoder, decoder, the full model
train/                  the training loop and checkpoint saving and loading
eval/                   loss and accuracy over a data loader
inference/              greedy and top-k generation
tests/                  unit tests and an offline pipeline run
```

## How examples are cut

Each line of a `.txt` file is one example. A line is split into a source (what the encoder reads) and a target (what the decoder must write). Short lines are split in half. Batches are padded to `source_len` and `target_len` with the pad token, and the loss ignores that token.

## Limitations

- **Long lines skip their middle.** A line longer than `source_len + target_len` tokens gives the line's first `source_len` tokens as source and its last `target_len` tokens as target. The target is therefore not the text that follows the source. Downloaded documents with few line breaks are affected most.
- **Defaults are small.** `batch_size` is 1 and the model has about 4 million parameters, which suits a laptop and a first run, not a useful model.
- **The loss ignores the pad token everywhere.** That is safe for T5, where the pad ID never appears as a real target token. A tokenizer that reuses its pad ID for a real token would have those tokens skipped.
- **Resume is by epoch.** Progress inside an interrupted epoch is lost, and that epoch restarts from its beginning.

## Origin

Written by the repository owner as a standalone version of the Part 2 encoder-decoder code, then made configurable so the stages can run as separate pipeline steps. Two bugs in the first version were fixed on the way: `TextFileDataset` crashed when it was created without shuffling, and `eval` called the model helpers with the wrong arguments.
