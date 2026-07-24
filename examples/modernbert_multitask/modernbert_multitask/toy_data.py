"""Deterministic, bundled toy datasets — no files, no network.

Two supervised text-classification tasks are generated in-code from
class-distinctive vocabulary so a tiny model can actually learn to separate
them in a few steps:

- ``sentiment``: binary (negative / positive).
- ``topic``: 3-way (sports / tech / food).

Generation is fully deterministic given the seed; train and eval use disjoint
RNG streams so eval sentences are fresh draws from the same templates.
"""

from __future__ import annotations

import random

from modernbert_multitask.task import Example, Task

_SENTIMENT_LABELS = ["negative", "positive"]
_SENTIMENT_WORDS: dict[int, list[str]] = {
    0: ["terrible", "awful", "horrible", "dreadful", "disappointing", "lousy", "boring", "worst"],
    1: [
        "great",
        "wonderful",
        "excellent",
        "fantastic",
        "amazing",
        "brilliant",
        "superb",
        "lovely",
    ],
}
_SENTIMENT_NOUNS = ["movie", "book", "meal", "trip", "show", "game", "album", "day"]
_SENTIMENT_TEMPLATES = [
    "the {noun} was really {a} and {b}",
    "what a {a} {noun}, truly {b}",
    "an utterly {a} and {b} {noun}",
    "i found the {noun} {a} and {b}",
]

_TOPIC_LABELS = ["sports", "tech", "food"]
_TOPIC_WORDS: dict[int, list[str]] = {
    0: ["team", "goal", "match", "player", "coach", "stadium", "championship", "league"],
    1: ["software", "algorithm", "network", "processor", "database", "server", "code", "chip"],
    2: ["recipe", "flavor", "kitchen", "ingredient", "cuisine", "chef", "dish", "dessert"],
}
_TOPIC_CONTEXTS = ["report", "story", "update", "article", "segment", "review"]
_TOPIC_TEMPLATES = [
    "the {a} and {b} led the {ctx}",
    "todays {ctx} covered the {a} and the {b}",
    "a {ctx} about the {a}, {b}, and more",
    "big {ctx}: {a} meets {b}",
]


def _make_examples(
    rng: random.Random,
    words: dict[int, list[str]],
    nouns: list[str],
    templates: list[str],
    count: int,
) -> list[Example]:
    """Generate ``count`` (text, label) pairs balanced across the label set."""
    labels = list(words)
    examples: list[Example] = []
    for index in range(count):
        label = labels[index % len(labels)]
        a, b = rng.sample(words[label], 2)
        template = rng.choice(templates)
        text = template.format(a=a, b=b, noun=rng.choice(nouns), ctx=rng.choice(nouns))
        examples.append((text, label))
    rng.shuffle(examples)
    return examples


def build_sentiment_task(n_train: int, n_eval: int, seed: int) -> Task:
    """Binary sentiment task."""
    train = _make_examples(
        random.Random(seed), _SENTIMENT_WORDS, _SENTIMENT_NOUNS, _SENTIMENT_TEMPLATES, n_train
    )
    evaluation = _make_examples(
        random.Random(seed + 1000),
        _SENTIMENT_WORDS,
        _SENTIMENT_NOUNS,
        _SENTIMENT_TEMPLATES,
        n_eval,
    )
    return Task(
        name="sentiment",
        num_labels=len(_SENTIMENT_LABELS),
        label_names=list(_SENTIMENT_LABELS),
        train=train,
        eval=evaluation,
    )


def build_topic_task(n_train: int, n_eval: int, seed: int) -> Task:
    """Three-way topic task."""
    train = _make_examples(
        random.Random(seed + 7), _TOPIC_WORDS, _TOPIC_CONTEXTS, _TOPIC_TEMPLATES, n_train
    )
    evaluation = _make_examples(
        random.Random(seed + 7000), _TOPIC_WORDS, _TOPIC_CONTEXTS, _TOPIC_TEMPLATES, n_eval
    )
    return Task(
        name="topic",
        num_labels=len(_TOPIC_LABELS),
        label_names=list(_TOPIC_LABELS),
        train=train,
        eval=evaluation,
    )


def build_toy_tasks(n_train: int, n_eval: int, seed: int) -> list[Task]:
    """Build the bundled sentiment + topic tasks."""
    return [
        build_sentiment_task(n_train, n_eval, seed),
        build_topic_task(n_train, n_eval, seed),
    ]
