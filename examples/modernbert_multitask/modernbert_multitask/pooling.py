"""Sentence pooling over ModernBERT token embeddings.

ModernBERT is an encoder without a dedicated pooled output, so we reduce the
per-token ``last_hidden_state`` to one vector per sequence here. Mean pooling
(the default) averages non-padding tokens; CLS pooling takes the first token.
"""

from __future__ import annotations

import torch


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average token embeddings, ignoring padding positions.

    Args:
        last_hidden_state: ``(batch, seq_len, hidden)`` encoder output.
        attention_mask: ``(batch, seq_len)`` 1 for real tokens, 0 for padding.

    Returns:
        ``(batch, hidden)`` mean-pooled embeddings.
    """
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


def cls_pool(last_hidden_state: torch.Tensor) -> torch.Tensor:
    """Take the first-token embedding as the sequence representation."""
    return last_hidden_state[:, 0]


def pool(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    strategy: str,
) -> torch.Tensor:
    """Dispatch to the requested pooling strategy."""
    if strategy == "mean":
        return mean_pool(last_hidden_state, attention_mask)
    if strategy == "cls":
        return cls_pool(last_hidden_state)
    raise ValueError(f"unknown pooling strategy: {strategy!r} (expected 'mean' or 'cls')")
