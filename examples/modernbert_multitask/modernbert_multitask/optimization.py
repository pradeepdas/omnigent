"""Optimizer and learning-rate schedule construction.

Standard transformer setup: AdamW with weight decay disabled on biases and
LayerNorm weights, plus a linear warmup-then-decay schedule.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers.optimization import get_linear_schedule_with_warmup

from modernbert_multitask.config import TrainConfig


def build_optimizer(model: nn.Module, train_config: TrainConfig) -> torch.optim.Optimizer:
    """AdamW with no weight decay on biases / normalisation parameters."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": train_config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=train_config.lr)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    train_config: TrainConfig,
    total_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear schedule with a warmup fraction of the total steps."""
    warmup_steps = int(total_steps * train_config.warmup_ratio)
    return get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
