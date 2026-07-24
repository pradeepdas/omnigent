"""Per-task evaluation metrics: accuracy and macro-F1.

Macro-F1 is computed by hand (per-class precision/recall averaged over classes)
so the project needs no scikit-learn dependency and runs fully offline.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from modernbert_multitask.model import MultiTaskModernBert
from modernbert_multitask.task import Task
from modernbert_multitask.tokenization import Tokenizer


@dataclass
class TaskMetrics:
    """Metrics for a single task's eval split."""

    accuracy: float
    macro_f1: float
    loss: float
    num_examples: int


def accuracy(predictions: list[int], labels: list[int]) -> float:
    """Fraction of exact matches."""
    if not labels:
        return 0.0
    correct = sum(int(p == y) for p, y in zip(predictions, labels, strict=True))
    return correct / len(labels)


def macro_f1(predictions: list[int], labels: list[int], num_labels: int) -> float:
    """Unweighted mean of per-class F1 across all ``num_labels`` classes."""
    if not labels:
        return 0.0
    f1s: list[float] = []
    for label in range(num_labels):
        pairs = list(zip(predictions, labels, strict=True))
        true_positive = sum(int(p == label and y == label) for p, y in pairs)
        predicted_positive = sum(int(p == label) for p in predictions)
        actual_positive = sum(int(y == label) for y in labels)
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / actual_positive if actual_positive else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s)


@torch.no_grad()
def evaluate_task(
    model: MultiTaskModernBert,
    tokenizer: Tokenizer,
    task: Task,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> TaskMetrics:
    """Run ``task``'s eval split through the model and score it."""
    model.eval()
    predictions: list[int] = []
    labels: list[int] = []
    total_loss = 0.0
    total = 0
    for start in range(0, len(task.eval), batch_size):
        batch = task.eval[start : start + batch_size]
        texts = [text for text, _ in batch]
        batch_labels = [label for _, label in batch]
        encoded = tokenizer(texts, max_length=max_length)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        label_tensor = torch.tensor(batch_labels, dtype=torch.long, device=device)
        output = model(task.name, input_ids, attention_mask, labels=label_tensor)
        predictions.extend(output.logits.argmax(dim=-1).tolist())
        labels.extend(batch_labels)
        total_loss += float(output.loss) * len(batch)
        total += len(batch)
    return TaskMetrics(
        accuracy=accuracy(predictions, labels),
        macro_f1=macro_f1(predictions, labels, task.num_labels),
        loss=total_loss / total if total else 0.0,
        num_examples=total,
    )


def evaluate_all(
    model: MultiTaskModernBert,
    tokenizer: Tokenizer,
    tasks: list[Task],
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> dict[str, TaskMetrics]:
    """Evaluate every task and return metrics keyed by task name."""
    return {
        task.name: evaluate_task(model, tokenizer, task, batch_size, max_length, device)
        for task in tasks
    }
