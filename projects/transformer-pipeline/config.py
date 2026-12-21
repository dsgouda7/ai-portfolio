"""Every setting of the pipeline in one place.

Where a value comes from, lowest priority first:
  1. the default written below
  2. a JSON file given with --config
  3. a command-line flag such as --batch-size 8
"""

import argparse
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # data: where the text comes from
    dataset_name: str = "common-pile/comma_v0.1_training_dataset"  # Hugging Face dataset, downloaded only if corpus_dir has no .txt files
    corpus_dir: str = "./data/commonscorpus"  # folder of .txt files; put your own files here to skip the download
    max_files: int = 20  # how many documents to download
    min_char_length: int = 1000  # skip downloaded documents shorter than this
    val_fraction: float = 0.1  # share of the files held back for validation

    # tokenizer and example shape
    tokenizer_name: str = "google-t5/t5-small"  # any Hugging Face seq2seq tokenizer that defines a pad token
    source_len: int = 64  # tokens the encoder reads
    target_len: int = 64  # tokens the decoder writes
    batch_size: int = 1

    # model size
    d_model: int = 64
    n_heads: int = 4
    num_encoder_layers: int = 2
    num_decoder_layers: int = 2
    dropout: float = 0.1  # chance of switching off each number in the three dropout places while training; 0 turns dropout off
    # training
    num_epochs: int = 10
    learning_rate: float = 1e-3
    log_every: int = 1  # print the loss every this many batches
    save_every: int = 1  # write last.pt every this many epochs; best.pt is written whenever validation loss improves
    resume: bool = False  # continue from last.pt in output_dir instead of starting from fresh weights
    seed: int = 7

    # inference
    prompt: str = "Hello, how are you?"
    new_tokens: int = 10
    top_k: int = 0  # 0 means greedy; 5 means sample among the 5 best tokens

    # outputs and hardware
    output_dir: str = "./runs/default"  # checkpoints and metrics are written here
    checkpoint: str = "best"  # which file eval and infer load from output_dir: best or last
    device: str = "auto"  # auto, cpu or cuda


# the settings that decide the shape of the model, so a saved checkpoint only loads into a model built from the same ones
MODEL_FIELDS = ("tokenizer_name", "d_model", "n_heads", "num_encoder_layers", "num_decoder_layers")


def with_model_from(config: Config, saved: Config) -> Config:
    """Keep the run's own settings, but take the model shape from the checkpoint."""
    values = asdict(config)
    values.update({name: getattr(saved, name) for name in MODEL_FIELDS})
    return Config(**values)


def parse_args(argv=None) -> tuple[str, Config]:
    parser = argparse.ArgumentParser(description="Train, evaluate and run an encoder-decoder Transformer.")
    parser.add_argument("stage", choices=["train", "eval", "infer", "all"], help="which step of the pipeline to run")
    parser.add_argument("--config", help="JSON file with settings; flags below override it")

    defaults = Config()
    for field in fields(Config):  # one flag per setting, e.g. --batch-size
        flag, kind = "--" + field.name.replace("_", "-"), type(getattr(defaults, field.name))
        if kind is bool:  # on/off settings get --resume and --no-resume
            parser.add_argument(flag, dest=field.name, default=None, action=argparse.BooleanOptionalAction)
        else:
            parser.add_argument(flag, dest=field.name, default=None, type=kind)
    args = parser.parse_args(argv)

    values = asdict(defaults)
    if args.config:
        from_file = json.loads(Path(args.config).read_text(encoding="utf-8"))
        unknown = set(from_file) - set(values)
        if unknown:
            raise ValueError(f"Unknown setting(s) in {args.config}: {sorted(unknown)}")
        values.update(from_file)
    values.update({name: value for name, value in vars(args).items() if name in values and value is not None})
    return args.stage, Config(**values)
