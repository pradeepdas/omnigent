# ModernBERT multi-task fine-tuning

A small, self-contained example of **multi-task supervised fine-tuning** for
[ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base): one shared
encoder with a per-task classification head, trained jointly across tasks.

This is genuine multi-task learning — **not** N independent models. There is a
single ModernBERT encoder; every task adds a small linear head, and the shared
encoder is updated by gradients from all tasks.

It runs two ways:

- **Offline toy (default).** A tiny, randomly-initialised ModernBERT plus
  bundled toy datasets. No downloads, no network — the full train + eval + save
  loop finishes on CPU in seconds. This is what the tests and the quickstart use.
- **Real data (opt-in).** The pretrained `answerdotai/ModernBERT-base` encoder
  fine-tuned on small subsets of real datasets (SST-2 + AG News) via
  HuggingFace `datasets`. **Requires network.**

## Design

```
                         ┌──────────────────────────┐
   "the movie was great" │                          │  sentiment head → 2 logits
  ───────────────────────▶   shared ModernBERT       ├────────────────────────────
   "goal, coach, league" │   encoder  (+ pooling)    │  topic head     → 3 logits
  ───────────────────────▶                          ├────────────────────────────
                         └──────────────────────────┘
     forward(task_name, input_ids, attention_mask, labels) routes to one head
```

- **Model** (`model.py`): `MultiTaskModernBert` holds the encoder and a
  `ModuleDict` of heads. `forward(task_name, ...)` encodes the batch, pools it,
  and applies that task's head, returning logits and (if labels are given)
  cross-entropy loss.
- **Pooling** (`pooling.py`): **mean pooling over non-padding tokens** by
  default (ModernBERT has no dedicated pooled output). `cls` pooling is also
  available via the `pooling` config field.
- **Tasks** (`task.py`, `toy_data.py`, `hf_data.py`): each adapter yields
  `(text, label)` pairs and knows its `num_labels`. The toy adapter generates
  data deterministically in-code; the HF adapter loads real subsets.
- **Batching** (`batching.py`): one epoch covers every example of every task
  once. `round_robin` cycles tasks; `proportional` samples a task in proportion
  to its data volume.
- **Training** (`training.py`): AdamW + linear warmup/decay, gradient clipping,
  task sampling, per-task eval (accuracy + macro-F1), and checkpointing.

### File layout

```
examples/modernbert_multitask/
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/
│   ├── toy.yaml            # offline, tiny random-init encoder + toy data
│   └── glue_real.yaml      # real: pretrained encoder + SST-2 + AG News (network)
├── modernbert_multitask/
│   ├── __init__.py
│   ├── config.py           # dataclasses + YAML loading
│   ├── pooling.py          # mean / cls pooling
│   ├── tokenization.py     # offline hashing tokenizer + HF tokenizer adapter
│   ├── task.py             # the Task container
│   ├── toy_data.py         # bundled deterministic toy datasets
│   ├── hf_data.py          # optional real datasets (HuggingFace)
│   ├── task_factory.py     # toy vs hf dispatch
│   ├── model.py            # MultiTaskModernBert + encoder builder
│   ├── batching.py         # task-aware multi-task sampler
│   ├── evaluation.py       # accuracy + macro-F1 (no sklearn)
│   ├── optimization.py     # AdamW + warmup schedule
│   ├── checkpoint.py       # save / load
│   ├── training.py         # the training loop
│   └── train.py            # CLI entry point
└── tests/
    └── test_smoke.py       # fast, offline CPU smoke test
```

## Install

```bash
cd examples/modernbert_multitask
pip install -r requirements.txt
# or, to get a console script and pytest wiring:
pip install -e .
```

`torch`, `transformers`, and `pyyaml` are enough for the toy config and the
tests. `datasets` is only needed for the real config.

## Quickstart (offline, no network)

```bash
cd examples/modernbert_multitask
python -m modernbert_multitask.train --config configs/toy.yaml
```

This builds a tiny random-init ModernBERT, trains jointly on the sentiment and
topic toy tasks, prints per-task accuracy / macro-F1, and writes a checkpoint to
`outputs/toy/`. Force offline behaviour on any config with `--tiny`:

```bash
python -m modernbert_multitask.train --config configs/glue_real.yaml --tiny --max-steps 20
```

Common overrides: `--epochs`, `--max-steps`, `--batch-size`, `--lr`,
`--sampling {round_robin,proportional}`, `--output-dir`, `--seed`.

## Real data (opt-in, requires network)

```bash
pip install "datasets>=2.19"
python -m modernbert_multitask.train --config configs/glue_real.yaml
```

Downloads `answerdotai/ModernBERT-base` and small subsets of GLUE SST-2 (binary
sentiment) and AG News (4-way topic). Both are single-text tasks. CPU works but
is slow with the ~150M-param encoder — set `device: cuda` in the config if you
have a GPU. Point any task at another HuggingFace dataset by editing the `tasks`
list (single text column + integer label column).

## Testing

```bash
cd examples/modernbert_multitask
python -m pytest tests/ -v
```

The smoke test constructs a tiny random-init ModernBERT, runs a few multi-task
training steps on CPU over the two toy tasks, and asserts that losses are
finite, per-task eval metrics are produced, and a checkpoint is written and
reloadable. It needs no network and finishes in a few seconds.

## Notes, assumptions, limitations

- **Offline vs. network.** The toy path and the tests are fully offline. Only
  `data.source: hf` (the real config) touches the network.
- **CPU-only by default.** Everything defaults to `device: cpu`. The tiny model
  is fast on CPU; the real pretrained model is not.
- **Toy data is illustrative.** The bundled datasets are generated from
  class-distinctive templates so a tiny model can learn them quickly — they
  demonstrate the mechanics, not a real benchmark.
- **Single-text tasks.** The tokenizer interface encodes one text per example;
  sentence-pair tasks (e.g. MNLI/MRPC) are out of scope for this example.
```
