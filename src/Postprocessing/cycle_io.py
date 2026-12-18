"""
Reading and writing the surrogate training cycles.

Layout of a dataset directory:

    data_dir/
        config.json             generator settings
        cycle_metadata.csv      one row per cycle (`Cycle.summary`)
        train/     cycle_0001.csv ...
        val/       ...
        test_id/   ...
        test_ood/  ...

A cycle CSV holds either the inputs only (`save_cycles(write_inputs=True)`:
`t` [s], `T_htf_in` [°C], `m_dot` [kg/s]) or a simulated cycle
(`save_cycle_data`, columns `CYCLE_DATA_COLUMNS`).

Cycles are duck-typed (any object with the attributes of
`src.Surrogate.Cycle`), so this module does not depend on the surrogate.
"""

import csv
import dataclasses
import json
import pathlib

import numpy as np

from src.constants import SPLITS

INPUT_COLUMNS = ["t", "T_htf_in", "m_dot"]

# Columns of a simulated cycle CSV (`save_cycle_data`): cycle identifiers and
# initial state (same value on every row), inputs, then the model outputs.
CYCLE_META_COLUMNS = ["cycle_id", "cycle_type", "split", "T_pcm_0", "melt_fraction_0"]
CYCLE_OUTPUT_COLUMNS = ["T_htf_out", "T_pcm", "melt_fraction", "H_pcm", "SoC"]
CYCLE_DATA_COLUMNS = CYCLE_META_COLUMNS + INPUT_COLUMNS + CYCLE_OUTPUT_COLUMNS


# =============================================================================
# Writing
# =============================================================================


def save_cycle_metadata(cycles, path):
    """Write one row per cycle (`cycle.summary()`) to a CSV."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [cycle.summary() for cycle in cycles]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_cycles(cycles, config, output_dir, write_inputs=True):
    """Write generated cycle inputs to disk (layout: see the module docstring).

    Args:
        cycles (list[Cycle]): Cycles from `generate_cycles`.
        config (InputGenerationConfig): Settings used to generate them (a
            dataclass), written to `config.json`.
        output_dir (str or pathlib.Path): Output directory (created if needed).
        write_inputs (bool): Also write one input CSV per cycle. Leave it off
            when the simulated cycles (`save_cycle_data`) go to the same
            `<split>/<cycle_id>.csv` paths: they hold the inputs too.
    """
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.json", "w") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)

    save_cycle_metadata(cycles, output_dir / "cycle_metadata.csv")

    if not write_inputs:
        return
    for cycle in cycles:
        split_dir = output_dir / cycle.split
        split_dir.mkdir(exist_ok=True)
        np.savetxt(
            split_dir / f"{cycle.cycle_id}.csv",
            np.column_stack([cycle.t, cycle.T_htf_in, cycle.m_dot]),
            delimiter=",",
            header=",".join(INPUT_COLUMNS),
            comments="",
        )


def save_cycle_data(path, cycle, outputs):
    """Write one simulated cycle: identifiers, inputs and model outputs.

    Columns (`CYCLE_DATA_COLUMNS`): `cycle_id`, `cycle_type`, `split`,
    `T_pcm_0` [°C] and `melt_fraction_0` [-] repeated on every row; `t` [s],
    `T_htf_in` [°C], `m_dot` [kg/s]; `T_htf_out` [°C], `T_pcm` [°C] and
    `melt_fraction` [-] (means over the whole store), `H_pcm` [J/m^3] (mean
    PCM enthalpy) and `SoC` [-].

    Args:
        path (str or pathlib.Path): Output CSV (parent folders are created).
        cycle (Cycle): The simulated cycle.
        outputs (dict): `CYCLE_OUTPUT_COLUMNS` -> array on `cycle.t`.
    """
    missing = set(CYCLE_OUTPUT_COLUMNS) - set(outputs)
    if missing:
        raise KeyError(f"Missing outputs: {sorted(missing)}")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = [cycle.cycle_id, cycle.cycle_type, cycle.split,
            repr(float(cycle.T_pcm_0)), repr(float(cycle.melt_fraction_0))]
    series = [cycle.t, cycle.T_htf_in, cycle.m_dot] + [
        np.asarray(outputs[name], dtype=float) for name in CYCLE_OUTPUT_COLUMNS
    ]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CYCLE_DATA_COLUMNS)
        for row in zip(*series):
            writer.writerow(meta + [repr(float(value)) for value in row])


# =============================================================================
# Reading
# =============================================================================


def read_cycle(csv_path):
    """Read one cycle CSV.

    Args:
        csv_path (str or pathlib.Path): Cycle CSV.

    Returns:
        tuple[dict, dict]: Numeric columns `{name: array}`, and text columns
        `{name: value in the first row}` (`cycle_id`, `cycle_type`, `split`).
    """
    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    columns, text = {}, {}
    for name in data.dtype.names:
        if data.dtype[name].kind == "U":
            text[name] = str(data[name][0])
        else:
            columns[name] = data[name].astype(float)
    return columns, text


def read_split(data_dir, split):
    """Read every cycle of one split, sorted by cycle id.

    Args:
        data_dir (str or pathlib.Path): Directory holding the split folders.
        split (str): Split name.

    Returns:
        list[tuple[dict, dict]]: One `(columns, meta)` pair per cycle:
        numeric columns `{name: array}`, and `meta` with `cycle_id`,
        `cycle_type` and `split`.
    """
    paths = sorted((pathlib.Path(data_dir) / split).glob("cycle_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No cycle CSVs found in {pathlib.Path(data_dir) / split}")

    cycles = []
    for path in paths:
        columns, text = read_cycle(path)
        meta = {
            "cycle_id": text.get("cycle_id", path.stem),
            "cycle_type": text.get("cycle_type", "unknown"),
            "split": split,
        }
        cycles.append((columns, meta))
    return cycles


def read_splits(data_dir, splits=SPLITS):
    """Read several splits: `{split: read_split(data_dir, split)}`."""
    return {split: read_split(data_dir, split) for split in splits}


def load_cycles(output_dir):
    """Read back the cycle inputs written by `save_cycles`.

    The per-cycle CSVs may be the input files of `save_cycles` or the
    simulated cycles of `save_cycle_data`; only `t`, `T_htf_in` and `m_dot`
    are read.

    Args:
        output_dir (str or pathlib.Path): Directory passed to `save_cycles`.

    Returns:
        list[dict]: One dict per cycle, in metadata order, with the fields of
        `src.Surrogate.Cycle` (rebuild one with `Cycle(**d)`).
    """
    output_dir = pathlib.Path(output_dir)
    with open(output_dir / "cycle_metadata.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    cycles = []
    for row in rows:
        with open(output_dir / row["split"] / f"{row['cycle_id']}.csv", newline="") as f:
            records = list(csv.DictReader(f))
        t, T_htf_in, m_dot = (
            np.array([float(r[name]) for r in records]) for name in INPUT_COLUMNS
        )
        cycles.append(
            {
                "cycle_id": row["cycle_id"],
                "cycle_type": row["cycle_type"],
                "split": row["split"],
                "t": t,
                "T_htf_in": T_htf_in,
                "m_dot": m_dot,
                "T_pcm_0": float(row["T_pcm_0"]),
                "melt_fraction_0": float(row["melt_fraction_0"]),
            }
        )
    return cycles
