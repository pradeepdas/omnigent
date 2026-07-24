"""Task-aware batching for multi-task training.

One epoch visits every example of every task exactly once, chunked into
per-task batches. The order in which those batches are handed to the training
loop is set by the sampling strategy:

- ``round_robin``: cycle tasks so heads update in a fixed rotation.
- ``proportional``: shuffle all batches together, so a task is sampled in
  proportion to how many batches (i.e. how much data) it has.

Each yielded item is ``(task_name, batch)`` where ``batch`` is a list of
``(text, label)`` examples.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from modernbert_multitask.task import Example, Task

# A batch handed to the model: which task, and its labelled examples.
TaskBatch = tuple[str, list[Example]]


def _chunk(examples: list[Example], batch_size: int) -> list[list[Example]]:
    return [examples[start : start + batch_size] for start in range(0, len(examples), batch_size)]


def steps_per_epoch(tasks: list[Task], batch_size: int) -> int:
    """Number of batches to cover every task once (ceil-division per task)."""
    return sum(-(-len(task.train) // batch_size) for task in tasks)


def _task_batches(task: Task, batch_size: int, rng: random.Random) -> list[list[Example]]:
    shuffled = list(task.train)
    rng.shuffle(shuffled)
    return _chunk(shuffled, batch_size)


def _round_robin(batches_by_task: dict[str, list[list[Example]]]) -> list[TaskBatch]:
    """Interleave one batch per task per round until all are consumed."""
    queues = {name: list(batches) for name, batches in batches_by_task.items()}
    order: list[TaskBatch] = []
    while any(queues.values()):
        for name, queue in queues.items():
            if queue:
                order.append((name, queue.pop(0)))
    return order


def _proportional(
    batches_by_task: dict[str, list[list[Example]]], rng: random.Random
) -> list[TaskBatch]:
    """Flatten all batches and shuffle — frequency tracks data volume."""
    order: list[TaskBatch] = [
        (name, batch) for name, batches in batches_by_task.items() for batch in batches
    ]
    rng.shuffle(order)
    return order


def epoch_schedule(
    tasks: list[Task],
    batch_size: int,
    sampling: str,
    rng: random.Random,
) -> list[TaskBatch]:
    """Build one epoch's ordered ``(task_name, batch)`` schedule."""
    batches_by_task = {task.name: _task_batches(task, batch_size, rng) for task in tasks}
    if sampling == "round_robin":
        return _round_robin(batches_by_task)
    if sampling == "proportional":
        return _proportional(batches_by_task, rng)
    raise ValueError(
        f"unknown sampling strategy: {sampling!r} (expected 'round_robin' or 'proportional')"
    )


def iter_batches(
    tasks: list[Task],
    batch_size: int,
    sampling: str,
    max_steps: int,
    rng: random.Random,
) -> Iterator[TaskBatch]:
    """Yield up to ``max_steps`` batches, looping epochs as needed."""
    produced = 0
    while produced < max_steps:
        for task_batch in epoch_schedule(tasks, batch_size, sampling, rng):
            yield task_batch
            produced += 1
            if produced >= max_steps:
                return
