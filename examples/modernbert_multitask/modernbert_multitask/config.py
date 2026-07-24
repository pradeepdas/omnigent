"""Typed experiment configuration and YAML loading.

The configuration is a nested set of dataclasses so every field has a type hint
and a default. ``load_config`` reads a YAML file and builds the tree; unknown
keys raise ``TypeError`` from the dataclass constructor, which surfaces config
typos early.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    """Encoder + head configuration.

    When ``tiny`` is true a small randomly-initialised ModernBERT is built from
    the dims below (no download, no network). When false the pretrained
    ``model_name`` encoder is downloaded via ``transformers``.
    """

    tiny: bool = True
    model_name: str = "answerdotai/ModernBERT-base"
    pooling: str = "mean"  # "mean" | "cls"
    dropout: float = 0.1
    # Random-init encoder dims — used only when ``tiny`` is true.
    hidden_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    intermediate_size: int = 128
    vocab_size: int = 8192
    max_position_embeddings: int = 256


@dataclass
class TaskSpec:
    """A HuggingFace-backed task (used only when ``DataConfig.source == 'hf'``).

    ``text_field`` names the single input column; pair tasks are out of scope
    for this example. ``num_labels`` may be left ``None`` to infer it from the
    loaded split.
    """

    name: str
    hf_dataset: str
    hf_config: str | None = None
    text_field: str = "text"
    label_field: str = "label"
    train_split: str = "train"
    eval_split: str = "validation"
    num_labels: int | None = None
    max_train: int = 1000
    max_eval: int = 200


@dataclass
class DataConfig:
    """Where training data comes from and how much of it to use."""

    source: str = "toy"  # "toy" | "hf"
    max_length: int = 64
    n_train: int = 240  # per toy task
    n_eval: int = 60  # per toy task
    seed: int = 0
    tasks: list[TaskSpec] = field(default_factory=list)  # only for source == "hf"


@dataclass
class TrainConfig:
    """Optimisation and loop control."""

    epochs: int = 3
    max_steps: int | None = None
    batch_size: int = 16
    lr: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    sampling: str = "proportional"  # "round_robin" | "proportional"
    eval_every: int | None = None  # steps between evals; None => only at the end
    log_every: int = 5
    seed: int = 0
    device: str = "cpu"
    output_dir: str = "outputs/toy"


@dataclass
class ExperimentConfig:
    """Full experiment: model + data + training."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an :class:`ExperimentConfig` from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    model = ModelConfig(**raw.get("model", {}))
    data_raw = dict(raw.get("data", {}))
    specs = [TaskSpec(**spec) for spec in data_raw.pop("tasks", [])]
    data = DataConfig(tasks=specs, **data_raw)
    train = TrainConfig(**raw.get("train", {}))
    return ExperimentConfig(model=model, data=data, train=train)
