from dataclasses import asdict

import torch

from config import Config


def save_checkpoint(model, config: Config, path) -> None:
    """Save the weights together with the settings that shaped the model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(config), "model_state": model.state_dict()}, path)


def load_checkpoint(path) -> tuple[Config, dict]:
    saved = torch.load(path, map_location="cpu")
    return Config(**saved["config"]), saved["model_state"]
