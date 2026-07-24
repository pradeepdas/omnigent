"""Optional real-data adapter backed by HuggingFace ``datasets``.

Selected via ``data.source: hf`` in the config. Each :class:`TaskSpec` names a
dataset, a text column, and a label column; a small subset is taken so runs stay
quick. This path REQUIRES network access to download the datasets — the toy
adapter is the offline default.
"""

from __future__ import annotations

from modernbert_multitask.config import TaskSpec
from modernbert_multitask.task import Example, Task


def _take(rows: list[dict], spec: TaskSpec, limit: int) -> list[Example]:
    """Map the first ``limit`` rows to (text, label) pairs."""
    examples: list[Example] = []
    for row in rows[:limit]:
        text = str(row[spec.text_field])
        label = int(row[spec.label_field])
        examples.append((text, label))
    return examples


def build_hf_task(spec: TaskSpec, seed: int) -> Task:
    """Load and subsample a single HuggingFace task (needs network)."""
    from datasets import load_dataset

    train_ds = load_dataset(spec.hf_dataset, spec.hf_config, split=spec.train_split)
    eval_ds = load_dataset(spec.hf_dataset, spec.hf_config, split=spec.eval_split)

    train_ds = train_ds.shuffle(seed=seed).select(range(min(spec.max_train, len(train_ds))))
    eval_ds = eval_ds.shuffle(seed=seed).select(range(min(spec.max_eval, len(eval_ds))))

    num_labels = spec.num_labels
    if num_labels is None:
        feature = train_ds.features[spec.label_field]
        num_labels = getattr(feature, "num_classes", None)
        if num_labels is None:
            num_labels = len({int(row[spec.label_field]) for row in train_ds})
    label_names = [f"label_{index}" for index in range(num_labels)]

    return Task(
        name=spec.name,
        num_labels=num_labels,
        label_names=label_names,
        train=_take(list(train_ds), spec, spec.max_train),
        eval=_take(list(eval_ds), spec, spec.max_eval),
    )


def build_hf_tasks(specs: list[TaskSpec], seed: int) -> list[Task]:
    """Load every configured HuggingFace task."""
    if not specs:
        raise ValueError("data.source == 'hf' requires at least one entry under data.tasks")
    return [build_hf_task(spec, seed) for spec in specs]
