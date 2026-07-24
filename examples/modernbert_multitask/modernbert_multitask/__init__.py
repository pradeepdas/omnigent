"""Multi-task supervised fine-tuning for ModernBERT.

One shared ModernBERT encoder feeds a per-task classification head. See the
package README for the design and how to run the toy (offline) and real
(network) configurations.
"""

from modernbert_multitask.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TaskSpec,
    TrainConfig,
    load_config,
)
from modernbert_multitask.model import MultiTaskModernBert, build_model
from modernbert_multitask.task import Task
from modernbert_multitask.training import train

__all__ = [
    "DataConfig",
    "ExperimentConfig",
    "ModelConfig",
    "MultiTaskModernBert",
    "Task",
    "TaskSpec",
    "TrainConfig",
    "build_model",
    "load_config",
    "train",
]
