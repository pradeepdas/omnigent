"""Tokenizers behind a single call interface.

Both tokenizers are callables ``(texts, max_length) -> {input_ids,
attention_mask}`` returning ``torch.LongTensor`` batches, so the training loop
never branches on which one it holds.

- :class:`HashingTokenizer` is dependency- and network-free: it hashes
  whitespace tokens into a fixed vocabulary. It pairs with the tiny random-init
  encoder for fully offline runs.
- :class:`HuggingFaceTokenizer` wraps ``AutoTokenizer`` for the real pretrained
  ModernBERT (needs a download the first time).
"""

from __future__ import annotations

import zlib
from typing import Protocol

import torch

from modernbert_multitask.config import ModelConfig


class Tokenizer(Protocol):
    """Callable that turns raw texts into padded id tensors."""

    def __call__(self, texts: list[str], max_length: int) -> dict[str, torch.Tensor]: ...


class HashingTokenizer:
    """Deterministic, offline tokenizer that hashes words into ``vocab_size``.

    IDs 0-3 are reserved for pad/cls/sep/unk; every whitespace token is mapped
    into ``[4, vocab_size)`` via a stable CRC32 hash. Because the paired encoder
    is randomly initialised, exact token identities do not matter — only that
    the mapping is consistent and collision-light enough for the toy data to be
    separable.
    """

    pad_id = 0
    cls_id = 1
    sep_id = 2
    unk_id = 3
    num_reserved = 4

    def __init__(self, vocab_size: int) -> None:
        if vocab_size <= self.num_reserved:
            raise ValueError(f"vocab_size must exceed {self.num_reserved}, got {vocab_size}")
        self.vocab_size = vocab_size

    def _token_id(self, token: str) -> int:
        span = self.vocab_size - self.num_reserved
        return self.num_reserved + (zlib.crc32(token.encode("utf-8")) % span)

    def _encode_one(self, text: str, max_length: int) -> list[int]:
        body = [self._token_id(tok) for tok in text.split()]
        # Reserve two slots for the cls/sep markers.
        body = body[: max(0, max_length - 2)]
        return [self.cls_id, *body, self.sep_id]

    def __call__(self, texts: list[str], max_length: int) -> dict[str, torch.Tensor]:
        encoded = [self._encode_one(text, max_length) for text in texts]
        width = max(len(ids) for ids in encoded)
        input_ids = torch.full((len(encoded), width), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), width), dtype=torch.long)
        for row, ids in enumerate(encoded):
            input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, : len(ids)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class HuggingFaceTokenizer:
    """Adapter over a pretrained ``AutoTokenizer`` (requires network once)."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)

    def __call__(self, texts: list[str], max_length: int) -> dict[str, torch.Tensor]:
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }


def build_tokenizer(model_config: ModelConfig) -> Tokenizer:
    """Build the tokenizer matching the encoder in ``model_config``."""
    if model_config.tiny:
        return HashingTokenizer(vocab_size=model_config.vocab_size)
    return HuggingFaceTokenizer(model_name=model_config.model_name)
