"""Fast, network-free smoke tests for the multi-task training pipeline.

Everything here uses a TINY random-init ModernBERT (a few thousand params) and
the bundled toy datasets, so the whole file runs on CPU in a couple of seconds
with no downloads. ``conftest.py`` sets the offline env vars before any import,
so an accidental network reach fails fast instead of hanging.
"""

from __future__ import annotations

import math
import random

import torch
from modernbert_multitask.batching import epoch_schedule, steps_per_epoch
from modernbert_multitask.checkpoint import load_checkpoint
from modernbert_multitask.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from modernbert_multitask.model import build_model
from modernbert_multitask.tokenization import HashingTokenizer
from modernbert_multitask.toy_data import build_toy_tasks
from modernbert_multitask.training import train


def _tiny_config(output_dir: str) -> ExperimentConfig:
    """A minimal offline config: tiny encoder, toy data, a handful of steps."""
    return ExperimentConfig(
        model=ModelConfig(
            tiny=True,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            vocab_size=512,
            max_position_embeddings=128,
        ),
        data=DataConfig(source="toy", max_length=24, n_train=32, n_eval=16, seed=0),
        train=TrainConfig(
            max_steps=12,
            batch_size=8,
            lr=1e-3,
            warmup_ratio=0.1,
            sampling="proportional",
            log_every=4,
            seed=0,
            device="cpu",
            output_dir=output_dir,
        ),
    )


def test_training_runs_with_finite_losses(tmp_path) -> None:
    """The full train+eval loop runs and every step loss is finite."""
    result = train(_tiny_config(str(tmp_path / "ckpt")))

    assert len(result.history) == 12
    assert all(math.isfinite(record.loss) for record in result.history)
    assert all(record.loss >= 0.0 for record in result.history)


def test_eval_returns_metrics_for_every_task(tmp_path) -> None:
    """Per-task metrics are produced and in-range for both toy tasks."""
    result = train(_tiny_config(str(tmp_path / "ckpt")))

    assert set(result.metrics) == {"sentiment", "topic"}
    for metrics in result.metrics.values():
        assert 0.0 <= metrics.accuracy <= 1.0
        assert 0.0 <= metrics.macro_f1 <= 1.0
        assert math.isfinite(metrics.loss)
        assert metrics.num_examples == 16


def test_checkpoint_is_written_and_reloadable(tmp_path) -> None:
    """A checkpoint is saved, and reloading it reproduces a working model."""
    output_dir = tmp_path / "ckpt"
    result = train(_tiny_config(str(output_dir)))

    assert (output_dir / "model.pt").is_file()
    assert (output_dir / "meta.json").is_file()
    assert result.checkpoint_dir == str(output_dir)

    model, label_names = load_checkpoint(output_dir)
    assert set(label_names) == {"sentiment", "topic"}

    tokenizer = HashingTokenizer(vocab_size=512)
    encoded = tokenizer(["the movie was great and wonderful"], max_length=24)
    output = model("sentiment", encoded["input_ids"], encoded["attention_mask"])
    assert output.logits.shape == (1, 2)
    assert torch.isfinite(output.logits).all()


def test_forward_routes_to_the_right_head() -> None:
    """Each task head produces logits sized to its own label count."""
    tasks = build_toy_tasks(n_train=8, n_eval=4, seed=0)
    head_specs = {task.name: task.num_labels for task in tasks}
    model = build_model(
        ModelConfig(
            tiny=True,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            vocab_size=512,
        ),
        head_specs,
    )
    tokenizer = HashingTokenizer(vocab_size=512)
    encoded = tokenizer(["a totally neutral sentence here"], max_length=16)

    sentiment = model("sentiment", encoded["input_ids"], encoded["attention_mask"])
    topic = model("topic", encoded["input_ids"], encoded["attention_mask"])
    assert sentiment.logits.shape == (1, 2)
    assert topic.logits.shape == (1, 3)


def test_sampler_covers_all_batches_once_per_epoch() -> None:
    """Both sampling strategies emit exactly one epoch of batches."""
    tasks = build_toy_tasks(n_train=16, n_eval=4, seed=0)
    expected = steps_per_epoch(tasks, batch_size=8)

    for sampling in ("round_robin", "proportional"):
        schedule = epoch_schedule(tasks, batch_size=8, sampling=sampling, rng=random.Random(0))
        assert len(schedule) == expected
        assert {name for name, _ in schedule} == {"sentiment", "topic"}
