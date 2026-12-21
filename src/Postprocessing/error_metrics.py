"""
Error metrics of predicted trajectories against reference trajectories, in
physical units (e.g. a surrogate against the dynamic model, or a coarse mesh
against a fine one):

- MAE, RMSE, maximum error and R2 per cycle (`cycle_metrics`),
- direction violation rate `r_dir`: the magnitude-weighted fraction of the
  predicted motion that opposes the reference direction,

      r_dir = sum_t |dP_t| * [sign(dP_t) * sign(dS_t) < 0] / sum_t |dP_t|,

  with `dP_t` and `dS_t` the step-to-step changes of the predicted and
  reference trajectories.

`compute_metrics` summarises them over cycles (mean, spread and worst).
"""

import numpy as np


def cycle_metrics(pred, true):
    """MAE, RMSE, maximum error and R2 of one cycle.

    Args:
        pred, true (numpy.ndarray): Predicted and reference `(T,)` series of
            one cycle, in physical units.

    Returns:
        dict: `MAE`, `RMSE`, `MaxError` (in the units of the series) and
        `R2` [-].
    """
    error = np.abs(pred - true)
    return {
        "MAE": float(error.mean()),
        "RMSE": float(np.sqrt((error**2).mean())),
        "MaxError": float(error.max()),
        "R2": float(1.0 - (error**2).sum() / (((true - true.mean()) ** 2).sum() + 1e-12)),
    }


def compute_metrics(predictions, truths):
    """Error statistics of one target, per cycle and summarised over cycles.

    Args:
        predictions, truths (list[numpy.ndarray]): One `(T,)` array per
            cycle, in physical units.

    Returns:
        dict: MAE / RMSE / max error / R2 / direction violation rate
        (mean, spread and worst over cycles).
    """
    per_cycle = [cycle_metrics(pred, true) for pred, true in zip(predictions, truths)]
    mae, rmse, max_error, r2 = (
        [m[name] for m in per_cycle] for name in ("MAE", "RMSE", "MaxError", "R2")
    )
    r_dir = [direction_violation_rate(pred, true) for pred, true in zip(predictions, truths)]

    return {
        "MAE_mean": float(np.mean(mae)),
        "MAE_std": float(np.std(mae)),
        "RMSE_mean": float(np.mean(rmse)),
        "RMSE_std": float(np.std(rmse)),
        "MaxError_mean": float(np.mean(max_error)),
        "MaxError_max": float(np.max(max_error)),
        "R2_mean": float(np.mean(r2)),
        "R2_min": float(np.min(r2)),
        "r_dir_mean": float(np.nanmean(r_dir)) if not np.all(np.isnan(r_dir)) else float("nan"),
        "r_dir_max": float(np.nanmax(r_dir)) if not np.all(np.isnan(r_dir)) else float("nan"),
    }


def direction_violation_rate(pred, true):
    """Magnitude-weighted fraction of predicted motion against the true direction.

        r_dir = sum_t |dP_t| * [sign(dP_t) * sign(dS_t) < 0] / sum_t |dP_t|

    with `dP_t` and `dS_t` the step-to-step changes of the predicted and
    reference (true) trajectories. Steps where either change is zero do not
    count as violations. Unlike the surrogate's monotonicity loss, which
    takes the direction from the sign of `T_htf_in - T_m`, this checks the
    predicted direction against the reference trajectory.

    Args:
        pred, true (numpy.ndarray): Predicted and reference `(T,)` series of
            one cycle (e.g. SoC).

    Returns:
        float: r_dir in [0, 1]; NaN if the prediction does not move at all.
    """
    d_pred, d_true = np.diff(pred), np.diff(true)
    motion = np.abs(d_pred)
    total = motion.sum()
    if total == 0.0:
        return float("nan")
    violation = np.sign(d_pred) * np.sign(d_true) < 0
    return float(motion[violation].sum() / total)
