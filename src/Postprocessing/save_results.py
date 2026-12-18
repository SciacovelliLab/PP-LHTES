"""
Save simulation results to CSV, and read them back.
"""

import csv
import pathlib

import numpy as np


def _open_csv(path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "w", newline="")


def save_pcm_result(result, path):
    """Save the PCM temperature/melt-fraction field to a long-format CSV.

    One row per (time step, axial cell, through-thickness node). Columns:
    `t` [s], `axial_node` [-], `y` [m], `H_pcm` [J/m^3], `T_pcm` [K],
    `melt_fraction` [-].

    Args:
        result: Simulation result (e.g. `SimulationResult`) with the arrays
            `t` `(n_t,)`, `y` `(Ny,)`, and `H_pcm`, `T_pcm`, `melt_fraction`
            `(n_t, Nx, Ny)`.
        path (str or pathlib.Path): Output CSV file path; parent directories
            are created if needed.
    """
    with _open_csv(path) as f:
        writer = csv.writer(f)
        writer.writerow(["t", "axial_node", "y", "H_pcm", "T_pcm", "melt_fraction"])

        for k, t in enumerate(result.t):
            for axial_node in range(result.H_pcm.shape[1]):
                for y, H_ij, T_ij, melt_ij in zip(
                    result.y,
                    result.H_pcm[k, axial_node],
                    result.T_pcm[k, axial_node],
                    result.melt_fraction[k, axial_node],
                ):
                    writer.writerow([t, axial_node, y, H_ij, T_ij, melt_ij])


def save_htf_result(result, path):
    """Save the HTF axial face temperature history to a long-format CSV.

    One row per (time step, axial face). Columns: `t` [s], `axial_face` [-],
    `x` [m], `T_htf` [K].

    Args:
        result: Simulation result (e.g. `SimulationResult`) with the arrays
            `t` `(n_t,)`, `x` `(Nx + 1,)` and `T_htf` `(n_t, Nx + 1)`.
        path (str or pathlib.Path): Output CSV file path; parent directories
            are created if needed.
    """
    with _open_csv(path) as f:
        writer = csv.writer(f)
        writer.writerow(["t", "axial_face", "x", "T_htf"])

        for t, T_htf in zip(result.t, result.T_htf):
            for axial_face, (x_i, T_htf_i) in enumerate(zip(result.x, T_htf)):
                writer.writerow([t, axial_face, x_i, T_htf_i])


def save_soc_result(result, path):
    """Save the state-of-charge history of the whole store to a CSV.

    One row per time step. Columns: `t` [s], `SoC` [-].

    Args:
        result: Simulation result (e.g. `SimulationResult`) with the arrays
            `t` and `soc`, both `(n_t,)`.
        path (str or pathlib.Path): Output CSV file path; parent directories
            are created if needed.
    """
    with _open_csv(path) as f:
        writer = csv.writer(f)
        writer.writerow(["t", "SoC"])
        for t, soc in zip(result.t, result.soc):
            writer.writerow([t, soc])


def save_time_series(path, **columns):
    """Save equally long 1-D series as the columns of a CSV.

    Example: `save_time_series(path, t=t, SoC=soc, T_htf_out=T_out)`.

    Args:
        path (str or pathlib.Path): Output CSV file path; parent directories
            are created if needed.
        **columns (array-like): Column name -> values, all of equal length.
    """
    names = list(columns)
    data = np.column_stack([np.asarray(columns[name], dtype=float) for name in names])

    with _open_csv(path) as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(data.tolist())


def load_time_series(path):
    """Read a CSV written by `save_time_series` back.

    Args:
        path (str or pathlib.Path): CSV file path.

    Returns:
        dict[str, numpy.ndarray]: Column name -> values.
    """
    data = np.genfromtxt(path, delimiter=",", names=True)
    return {name: np.atleast_1d(data[name]) for name in data.dtype.names}


def save_sweep_result(x, y, z, path, x_name="x", y_name="y", z_name="z"):
    """Save a 2-D parameter-sweep result to a long-format CSV.

    One row per `(x, y)` combination. Columns: `x_name`, `y_name`, `z_name`.

    Args:
        x (array-like): Values of the first swept parameter, shape `(n_x,)`.
        y (array-like): Values of the second swept parameter, shape `(n_y,)`.
        z (array-like): Result, shape `(n_y, n_x)` (`z[j, i]` belongs to
            `x[i]`, `y[j]`); `nan` for cases without a result.
        path (str or pathlib.Path): Output CSV file path; parent directories
            are created if needed.
        x_name, y_name, z_name (str): Column headers.
    """
    z = np.asarray(z, dtype=float)

    with _open_csv(path) as f:
        writer = csv.writer(f)
        writer.writerow([x_name, y_name, z_name])
        for j, y_j in enumerate(y):
            for i, x_i in enumerate(x):
                writer.writerow([x_i, y_j, z[j, i]])


def load_sweep_result(path):
    """Read a CSV written by `save_sweep_result` back.

    Args:
        path (str or pathlib.Path): CSV file path.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: `x` (shape
        `(n_x,)`), `y` (shape `(n_y,)`) and `z` (shape `(n_y, n_x)`), as
        passed to `save_sweep_result`.
    """
    data = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2)
    x = list(dict.fromkeys(data[:, 0]))  # first-seen order
    y = list(dict.fromkeys(data[:, 1]))
    z = np.full((len(y), len(x)), np.nan)
    for x_i, y_j, z_ji in data:
        z[y.index(y_j), x.index(x_i)] = z_ji
    return np.array(x), np.array(y), z

