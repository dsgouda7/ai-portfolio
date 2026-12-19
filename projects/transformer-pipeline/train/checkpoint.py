import os
from dataclasses import asdict
from pathlib import Path

import torch

from config import Config


def save_checkpoint(path, model, config: Config, optimizer=None, epoch=0, best_val_loss=float('inf')):
    """Save the weights, the settings that shaped the model, and (optionally) the optimizer so training can resume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    saved = {
        'config': asdict(config),
        'model_state': model.state_dict(),
        'epoch': epoch,  # how many epochs are finished
        'best_val_loss': best_val_loss,
    }
    if optimizer is not None:
        saved['optimizer_state'] = optimizer.state_dict()

    # write to a temporary file first, then rename it over the real one,
    # so a crash in the middle of saving never leaves a half-written checkpoint
    temp_path = path.with_name(path.name + '.tmp')
    torch.save(saved, temp_path)
    os.replace(temp_path, path)


def load_checkpoint(path) -> dict:
    saved = torch.load(path, map_location='cpu')
    saved['config'] = Config(**saved['config'])
    return saved
