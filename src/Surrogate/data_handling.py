"""
Data handling for the GRU surrogate: turn the simulated cycles into input /
target arrays, normalise them, and wrap them as PyTorch datasets.

The cycles are read from disk beforehand with `src.Postprocessing.read_split`
/ `read_splits`, which give one `(columns, meta)` pair per cycle: numeric
columns `{name: array}` of the cycle CSV (`t`, `T_htf_in`, `m_dot`,
`T_htf_out`, `T_pcm`, `melt_fraction`, `H_pcm`, `SoC`, `T_pcm_0`,
`melt_fraction_0`; temperatures in °C) and `meta` (`cycle_id`, `cycle_type`,
`split`).

Each cycle provides three kinds of arrays:

- inputs `(T, n_features)`: the driving signals at every time step, chosen
  with `features` (CSV columns, or derived ones such as `dT_htf_in`, the
  step change of the inlet temperature, zero at `t = 0`),
- initial state `(n_initial,)`: the value of the `initial_state` columns at
  `t = 0` (e.g. the initial SoC), used to initialise the GRU hidden state,
- targets `(T, n_targets)`: the outputs to predict, chosen with `targets`.

Normalisation (z-score) is fitted on the training split only.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

# Columns computed from the CSV ones, available in every cycle.
DERIVED_COLUMNS = {
    "dT_htf_in": lambda columns: np.diff(
        columns["T_htf_in"], prepend=columns["T_htf_in"][0]
    ),
}


# =============================================================================
# Cycle arrays
# =============================================================================


def add_derived_columns(columns, derived_columns=None):
    """Return `columns` plus the computed ones.

    Args:
        columns (dict): Column name -> array, as read from a cycle CSV.
        derived_columns (dict): Extra columns to compute, `name -> function
            (columns) -> array` (e.g. the SoC for other reference
            temperatures, from `H_pcm`); added to `DERIVED_COLUMNS`.

    Returns:
        dict: A new dict with the original and the derived columns.
    """
    columns = dict(columns)
    for name, compute in {**DERIVED_COLUMNS, **(derived_columns or {})}.items():
        columns[name] = compute(columns)
    return columns


def build_cycle(columns, features, targets, initial_state, meta):
    """Assemble the model arrays of one cycle.

    Args:
        columns (dict): Column name -> array, from `add_derived_columns`.
        features (sequence[str]): Input feature names.
        targets (sequence[str]): Target names.
        initial_state (sequence[str]): Columns whose `t = 0` value forms the
            initial state.
        meta (dict): Cycle identifiers (`cycle_id`, `cycle_type`, `split`).

    Returns:
        dict: `t` (T,), `T_htf_in` (T,) [°C], `inputs` (T, n_features),
        `initial` (n_initial,), `target` (T, n_targets), `meta`.
    """

    def column(name):
        if name not in columns:
            raise KeyError(f"Unknown column '{name}'; available: {sorted(columns)}")
        return columns[name]

    return {
        "t": columns["t"],
        "T_htf_in": columns["T_htf_in"],
        "inputs": np.column_stack([column(name) for name in features]),
        "initial": np.array([column(name)[0] for name in initial_state]),
        "target": np.column_stack([column(name) for name in targets]),
        "meta": meta,
    }


def build_split(cycles, features, targets, initial_state, derived_columns=None):
    """Assemble the model arrays of every cycle of one split.

    Args:
        cycles (list[tuple[dict, dict]]): `(columns, meta)` pairs, e.g. from
            `src.Postprocessing.read_split`.
        features, targets, initial_state (sequence[str]): See `build_cycle`.
        derived_columns (dict): See `add_derived_columns`.

    Returns:
        list[dict]: One `build_cycle` dict per cycle.
    """
    return [
        build_cycle(
            add_derived_columns(columns, derived_columns),
            features=features,
            targets=targets,
            initial_state=initial_state,
            meta=meta,
        )
        for columns, meta in cycles
    ]


# =============================================================================
# Normalisation
# =============================================================================


class NormStats:
    """Z-score statistics of inputs, initial state and targets.

    Fitted on the training split only, applied to every split. Constant
    columns get a unit standard deviation, so they normalise to zero.
    """

    def __init__(self, input_mean, input_std, initial_mean, initial_std, target_mean, target_std):
        self.input_mean = np.asarray(input_mean, dtype=float)
        self.input_std = np.asarray(input_std, dtype=float)
        self.initial_mean = np.asarray(initial_mean, dtype=float)
        self.initial_std = np.asarray(initial_std, dtype=float)
        self.target_mean = np.asarray(target_mean, dtype=float)
        self.target_std = np.asarray(target_std, dtype=float)

    @classmethod
    def fit(cls, cycles):
        """Fit the statistics on a list of cycles (training split)."""

        def mean_std(values):
            std = values.std(axis=0)
            return values.mean(axis=0), np.where(std > 1e-12, std, 1.0)

        inputs = np.concatenate([c["inputs"] for c in cycles])
        initial = np.stack([c["initial"] for c in cycles])
        target = np.concatenate([c["target"] for c in cycles])
        return cls(*mean_std(inputs), *mean_std(initial), *mean_std(target))

    def to_dict(self):
        return {name: value.tolist() for name, value in vars(self).items()}

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def normalise_inputs(self, x):
        return (x - self.input_mean) / self.input_std

    def normalise_initial(self, x0):
        return (x0 - self.initial_mean) / self.initial_std

    def normalise_target(self, y):
        return (y - self.target_mean) / self.target_std

    def denormalise_target(self, y_norm):
        """Undo the target normalisation (numpy array or torch tensor)."""
        if isinstance(y_norm, torch.Tensor):
            return y_norm * torch.as_tensor(
                self.target_std, dtype=y_norm.dtype, device=y_norm.device
            ) + torch.as_tensor(self.target_mean, dtype=y_norm.dtype, device=y_norm.device)
        return y_norm * self.target_std + self.target_mean


# =============================================================================
# PyTorch dataset
# =============================================================================


class LHTESDataset(Dataset):
    """One split as a PyTorch dataset.

    Each item is `(x, x0, y)`: normalised inputs `(T, n_features)`,
    normalised initial state `(n_initial,)` and normalised targets
    `(T, n_targets)`.
    """

    def __init__(self, cycles, stats):
        self.cycles = cycles
        self.stats = stats

    def __len__(self):
        return len(self.cycles)

    def __getitem__(self, idx):
        cycle = self.cycles[idx]
        return (
            torch.tensor(self.stats.normalise_inputs(cycle["inputs"]), dtype=torch.float32),
            torch.tensor(self.stats.normalise_initial(cycle["initial"]), dtype=torch.float32),
            torch.tensor(self.stats.normalise_target(cycle["target"]), dtype=torch.float32),
        )


def build_datasets(splits, features, targets, initial_state, derived_columns=None):
    """Wrap every split as a dataset, normalised with the statistics of the
    training split.

    Args:
        splits (dict[str, list[tuple[dict, dict]]]): Split name -> its
            `(columns, meta)` pairs, e.g. from `src.Postprocessing.read_splits`;
            must contain `train`.
        features, targets, initial_state (sequence[str]): See `build_cycle`.
        derived_columns (dict): See `add_derived_columns`.

    Returns:
        tuple[dict[str, LHTESDataset], NormStats]: Datasets by split name,
        and the normalisation statistics.
    """
    cycles = {
        split: build_split(split_cycles, features, targets, initial_state, derived_columns)
        for split, split_cycles in splits.items()
    }
    stats = NormStats.fit(cycles["train"])
    return {split: LHTESDataset(c, stats) for split, c in cycles.items()}, stats
