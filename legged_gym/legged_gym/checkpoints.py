"""Resolve numeric training checkpoints without importing Isaac Gym."""

from pathlib import Path


def checkpoint_path(directory, checkpoint=-1):
    directory = Path(directory)
    if checkpoint == -1:
        models = [path for path in directory.glob("model_*.pt") if path.is_file() and path.stem[6:].isdigit()]
        if not models:
            raise FileNotFoundError(f"No model_<iteration>.pt files in {directory}")
        return max(models, key=lambda path: int(path.stem[6:]))
    path = directory / f"model_{checkpoint}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
