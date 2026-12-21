"""Surrogate-model tooling.

- `input_data_generation`: input trajectories for the training data,

      from src.Surrogate import InputGenerationConfig, generate_cycles

- `data_handling`: building, normalising and wrapping the simulated cycles
  (read from disk with `src.Postprocessing.read_splits`),
- `gru_model`: the GRU surrogate (model only),
- `loss_function`: training losses (MSE + SoC monotonicity penalty),
- `training`: model-agnostic training, checkpointing and prediction,

      from src.Surrogate.data_handling import build_datasets
      from src.Surrogate.gru_model import GRUSurrogate
      from src.Surrogate.loss_function import MSEWithMonotonicity
      from src.Surrogate.training import TrainingConfig, train, load_model

These need PyTorch; they are not imported here, so that the data
generation (and its worker processes) does not load it.

The error metrics of the predictions are in `src.Postprocessing`
(`compute_metrics`, `cycle_metrics`, `direction_violation_rate`).
"""

from .input_data_generation import (
    GENERATORS,
    Cycle,
    InputGenerationConfig,
    generate_cycles,
)

__all__ = [
    "GENERATORS",
    "Cycle",
    "InputGenerationConfig",
    "generate_cycles",
]
