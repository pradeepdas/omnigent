"""Build the task list from a :class:`DataConfig`, dispatching on the source.

Keeps the ``toy`` vs ``hf`` decision in one place so the training loop only ever
sees a ready ``list[Task]``.
"""

from __future__ import annotations

from modernbert_multitask.config import DataConfig
from modernbert_multitask.hf_data import build_hf_tasks
from modernbert_multitask.task import Task
from modernbert_multitask.toy_data import build_toy_tasks


def build_tasks(data_config: DataConfig) -> list[Task]:
    """Construct tasks for the configured data source."""
    if data_config.source == "toy":
        return build_toy_tasks(
            n_train=data_config.n_train,
            n_eval=data_config.n_eval,
            seed=data_config.seed,
        )
    if data_config.source == "hf":
        return build_hf_tasks(data_config.tasks, seed=data_config.seed)
    raise ValueError(f"unknown data source: {data_config.source!r} (expected 'toy' or 'hf')")
