import json
from pathlib import Path

import torch

from config import parse_args, with_model_from
from data_loaders.text_data_loader.encoder_decoder_dataset_builder import EncoderDecoderDatasetBuilder
from eval.eval import evaluate
from inference.infer import TransformerInfer
from train.checkpoint import load_checkpoint
from train.train import TransformerTrainer
from transformer_llm.encoder_decoder_transformer import EncoderDecoderTransformerLM


def pick_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def build_model(config, vocab_size, device):
    model = EncoderDecoderTransformerLM(
        vocab_size=vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        num_encoder_layers=config.num_encoder_layers,
        num_decoder_layers=config.num_decoder_layers,
        dropout=config.dropout,
    )
    return model.to(device)


def generate(model, builder, config):
    tokenizer = builder.tokenizer.tokenizer
    # top_k of 0 means greedy decoding, which TransformerInfer expects as None
    infer = TransformerInfer(model, tokenizer, bos_token_id=builder.pad_token_id, top_k=config.top_k or None)
    return infer.generate(tokenizer.encode(config.prompt), new_tokens=config.new_tokens)


def train(config, builder, device):
    train_loader, val_loader = builder.load_dataset()

    vocab_size = builder.tokenizer.vocab_size
    model = build_model(config, vocab_size, device)

    print(f'Generated text before training: {generate(model, builder, config)}')
    trainer = TransformerTrainer(
        model, vocab_size, builder.pad_token_id,
        num_epochs=config.num_epochs, learning_rate=config.learning_rate, log_every=config.log_every,
        config=config, checkpoint_dir=config.output_dir, save_every=config.save_every,
    )
    # the trainer writes last.pt and best.pt into output_dir while it trains
    trainer.train(train_loader, val_loader, resume=config.resume)
    print(f'Generated text after training: {generate(model, builder, config)}')


def load_model(config, device):
    # the model's shape comes from the checkpoint; everything else (batch size, prompt, ...) from this run
    path = Path(config.output_dir) / f'{config.checkpoint}.pt'
    if not path.exists():
        raise FileNotFoundError(f'No checkpoint at {path}. Run the train stage first, or set --checkpoint to best or last.')
    saved = load_checkpoint(path)
    config = with_model_from(config, saved['config'])
    builder = EncoderDecoderDatasetBuilder(config)
    model = build_model(config, builder.tokenizer.vocab_size, device)
    model.load_state_dict(saved['model_state'])
    print(f"Loaded {path.name} (epoch {saved['epoch']})")
    return config, builder, model


def evaluate_model(model, builder, config):
    _, val_loader = builder.load_dataset()
    metrics = evaluate(model, val_loader, builder.tokenizer.vocab_size, builder.pad_token_id)
    print(f"Validation loss: {metrics['loss']:.3f}, accuracy: {metrics['accuracy']:.1%}")

    # a pipeline can read this file to decide whether the run is good enough
    metrics_path = Path(config.output_dir) / 'metrics.json'
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics


def main(argv=None):
    stage, config = parse_args(argv)

    # set the random seed for reproducibility
    # not setting this would lead to non-reproducible results across runs
    torch.manual_seed(config.seed)
    device = pick_device(config.device)

    if stage in ('train', 'all'):
        train(config, EncoderDecoderDatasetBuilder(config), device)

    if stage != 'train':
        # eval, infer and all load the saved checkpoint, so every stage sees exactly the same model
        config, builder, model = load_model(config, device)
        if stage in ('eval', 'all'):
            evaluate_model(model, builder, config)
        if stage == 'infer':
            print(generate(model, builder, config))


if __name__ == '__main__':
    main()
