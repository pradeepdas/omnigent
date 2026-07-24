"""Save and restore a trained multi-task model.

A checkpoint is a directory holding the encoder config, head specs, pooling /
dropout settings, and the model weights. Because the encoder config is saved,
:func:`load_checkpoint` rebuilds the exact architecture and loads weights with
no network — even for models that were originally pretrained.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from modernbert_multitask.model import MultiTaskModernBert

_WEIGHTS_FILE = "model.pt"
_META_FILE = "meta.json"


def save_checkpoint(
    model: MultiTaskModernBert,
    head_specs: dict[str, int],
    label_names: dict[str, list[str]],
    output_dir: str | Path,
) -> Path:
    """Write weights + metadata to ``output_dir`` and return its path."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "encoder_config": model.encoder.config.to_dict(),
        "head_specs": head_specs,
        "label_names": label_names,
        "pooling": model.pooling,
        "dropout": float(model.dropout.p),
    }
    (directory / _META_FILE).write_text(json.dumps(meta, indent=2))
    torch.save(model.state_dict(), directory / _WEIGHTS_FILE)
    return directory


def load_checkpoint(
    checkpoint_dir: str | Path,
) -> tuple[MultiTaskModernBert, dict[str, list[str]]]:
    """Rebuild the model from a checkpoint and return it with its label names."""
    from transformers import ModernBertConfig, ModernBertModel

    directory = Path(checkpoint_dir)
    meta = json.loads((directory / _META_FILE).read_text())

    encoder = ModernBertModel(ModernBertConfig(**meta["encoder_config"]))
    model = MultiTaskModernBert(
        encoder=encoder,
        head_specs=meta["head_specs"],
        pooling=meta["pooling"],
        dropout=meta["dropout"],
    )
    state = torch.load(directory / _WEIGHTS_FILE, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, meta["label_names"]
