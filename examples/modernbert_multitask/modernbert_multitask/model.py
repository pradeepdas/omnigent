"""The shared-encoder / per-task-head multi-task model.

There is exactly one ModernBERT encoder. Each task owns a small linear head in
a ``ModuleDict``; ``forward(task_name, ...)`` routes a batch through the shared
encoder, pools it, and applies the head for that task. This is genuine
multi-task learning — the encoder's parameters are updated by gradients from
every task, not N independent models.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from modernbert_multitask.config import ModelConfig
from modernbert_multitask.pooling import pool


@dataclass
class TaskOutput:
    """Return value of :meth:`MultiTaskModernBert.forward`."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None


def build_encoder(model_config: ModelConfig) -> nn.Module:
    """Build the shared encoder — tiny random-init or pretrained.

    Tiny mode constructs a small ``ModernBertModel`` from explicit dims with no
    download. Real mode downloads ``model_config.model_name``.
    """
    from transformers import ModernBertConfig, ModernBertModel

    if model_config.tiny:
        config = ModernBertConfig(
            vocab_size=model_config.vocab_size,
            hidden_size=model_config.hidden_size,
            num_hidden_layers=model_config.num_hidden_layers,
            num_attention_heads=model_config.num_attention_heads,
            intermediate_size=model_config.intermediate_size,
            max_position_embeddings=model_config.max_position_embeddings,
            pad_token_id=0,
            global_attn_every_n_layers=1,
            local_attention=16,
            reference_compile=False,
            attn_implementation="eager",
        )
        return ModernBertModel(config)
    return ModernBertModel.from_pretrained(model_config.model_name)


class MultiTaskModernBert(nn.Module):
    """One ModernBERT encoder with a linear head per task."""

    def __init__(
        self,
        encoder: nn.Module,
        head_specs: dict[str, int],
        pooling: str = "mean",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.pooling = pooling
        hidden_size = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict(
            {name: nn.Linear(hidden_size, num_labels) for name, num_labels in head_specs.items()}
        )

    def forward(
        self,
        task_name: str,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> TaskOutput:
        """Route a batch through the shared encoder to ``task_name``'s head."""
        if task_name not in self.heads:
            raise KeyError(f"no head for task {task_name!r}; known tasks: {list(self.heads)}")
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = pool(encoded.last_hidden_state, attention_mask, self.pooling)
        logits = self.heads[task_name](self.dropout(pooled))
        loss = None if labels is None else F.cross_entropy(logits, labels)
        return TaskOutput(logits=logits, loss=loss)


def build_model(model_config: ModelConfig, head_specs: dict[str, int]) -> MultiTaskModernBert:
    """Assemble the encoder and heads into a :class:`MultiTaskModernBert`."""
    encoder = build_encoder(model_config)
    return MultiTaskModernBert(
        encoder=encoder,
        head_specs=head_specs,
        pooling=model_config.pooling,
        dropout=model_config.dropout,
    )
