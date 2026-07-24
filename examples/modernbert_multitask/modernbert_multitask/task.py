"""The :class:`Task` container shared by every dataset adapter.

A task bundles its labelled examples with the metadata the model and training
loop need: how many labels it has and their human-readable names. Adapters
(``toy_data``, ``hf_data``) all produce ``Task`` instances so the rest of the
pipeline is source-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass

# One labelled example: (text, integer label).
Example = tuple[str, int]


@dataclass(frozen=True)
class Task:
    """A single supervised text-classification task."""

    name: str
    num_labels: int
    label_names: list[str]
    train: list[Example]
    eval: list[Example]

    def __post_init__(self) -> None:
        if len(self.label_names) != self.num_labels:
            raise ValueError(
                f"task {self.name!r}: {len(self.label_names)} label names "
                f"but num_labels={self.num_labels}"
            )
