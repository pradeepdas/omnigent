"""The multi-task training loop and its orchestration.

``train`` wires the pieces together — tasks, tokenizer, model, optimizer,
schedule — and runs a single loop that samples across tasks, updates the shared
encoder plus the sampled task's head, evaluates, and checkpoints. Each concern
lives in its own module; this file only sequences them.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field

import torch

from modernbert_multitask.batching import iter_batches, steps_per_epoch
from modernbert_multitask.checkpoint import save_checkpoint
from modernbert_multitask.config import ExperimentConfig
from modernbert_multitask.evaluation import TaskMetrics, evaluate_all
from modernbert_multitask.model import build_model
from modernbert_multitask.optimization import build_optimizer, build_scheduler
from modernbert_multitask.task import Task
from modernbert_multitask.task_factory import build_tasks
from modernbert_multitask.tokenization import build_tokenizer

logger = logging.getLogger("modernbert_multitask")

_GRAD_CLIP_NORM = 1.0


@dataclass
class StepRecord:
    """One training step's bookkeeping."""

    step: int
    task: str
    loss: float
    lr: float


@dataclass
class TrainResult:
    """Everything a caller (CLI or test) needs after training."""

    history: list[StepRecord] = field(default_factory=list)
    metrics: dict[str, TaskMetrics] = field(default_factory=dict)
    checkpoint_dir: str = ""
    total_steps: int = 0


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _resolve_total_steps(config: ExperimentConfig, tasks: list[Task]) -> int:
    per_epoch = steps_per_epoch(tasks, config.train.batch_size)
    if config.train.max_steps is not None:
        return max(1, config.train.max_steps)
    return max(1, per_epoch * config.train.epochs)


def _run_batch(
    model: torch.nn.Module,
    tokenizer,
    task_name: str,
    batch: list[tuple[str, int]],
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    """Tokenize one batch and return its scalar loss (with grad)."""
    texts = [text for text, _ in batch]
    labels = [label for _, label in batch]
    encoded = tokenizer(texts, max_length=max_length)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    label_tensor = torch.tensor(labels, dtype=torch.long, device=device)
    output = model(task_name, input_ids, attention_mask, labels=label_tensor)
    return output.loss


def train(config: ExperimentConfig) -> TrainResult:
    """Run multi-task training end to end and return the results."""
    _set_seed(config.train.seed)
    device = torch.device(config.train.device)

    tasks = build_tasks(config.data)
    tokenizer = build_tokenizer(config.model)
    head_specs = {task.name: task.num_labels for task in tasks}
    label_names = {task.name: task.label_names for task in tasks}

    model = build_model(config.model, head_specs).to(device)
    total_steps = _resolve_total_steps(config, tasks)
    optimizer = build_optimizer(model, config.train)
    scheduler = build_scheduler(optimizer, config.train, total_steps)

    logger.info(
        "training %d steps over tasks %s (sampling=%s, tiny=%s)",
        total_steps,
        [task.name for task in tasks],
        config.train.sampling,
        config.model.tiny,
    )

    result = TrainResult(total_steps=total_steps)
    rng = random.Random(config.train.seed)
    model.train()

    batches = iter_batches(tasks, config.train.batch_size, config.train.sampling, total_steps, rng)
    for step, (task_name, batch) in enumerate(batches, start=1):
        loss = _run_batch(model, tokenizer, task_name, batch, config.data.max_length, device)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), _GRAD_CLIP_NORM)
        optimizer.step()
        scheduler.step()

        loss_value = loss.detach().item()
        current_lr = scheduler.get_last_lr()[0]
        result.history.append(StepRecord(step, task_name, loss_value, current_lr))
        if step % config.train.log_every == 0 or step == total_steps:
            logger.info(
                "step %d/%d task=%s loss=%.4f lr=%.2e",
                step,
                total_steps,
                task_name,
                loss_value,
                current_lr,
            )

        if config.train.eval_every and step % config.train.eval_every == 0:
            _log_eval(model, tokenizer, tasks, config, device, step)
            model.train()

    result.metrics = evaluate_all(
        model,
        tokenizer,
        tasks,
        config.train.batch_size,
        config.data.max_length,
        device,
    )
    for name, metrics in result.metrics.items():
        logger.info(
            "final eval task=%s acc=%.3f macro_f1=%.3f loss=%.4f",
            name,
            metrics.accuracy,
            metrics.macro_f1,
            metrics.loss,
        )

    checkpoint_dir = save_checkpoint(model, head_specs, label_names, config.train.output_dir)
    result.checkpoint_dir = str(checkpoint_dir)
    logger.info("saved checkpoint to %s", checkpoint_dir)
    return result


def _log_eval(model, tokenizer, tasks, config, device, step) -> None:
    metrics = evaluate_all(
        model,
        tokenizer,
        tasks,
        config.train.batch_size,
        config.data.max_length,
        device,
    )
    for name, task_metrics in metrics.items():
        logger.info(
            "eval@%d task=%s acc=%.3f macro_f1=%.3f",
            step,
            name,
            task_metrics.accuracy,
            task_metrics.macro_f1,
        )
