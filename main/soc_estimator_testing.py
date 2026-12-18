"""
SoC estimator testing: compare the pretrained GRU SoC estimator
(results/trained_surrogate/SoC_estimator.pt) with the dynamic model on the
test cycles of main/training_data_generation.py.

Procedure:

1. Load the estimator and the test_id and test_ood cycles. The estimator
   file holds everything needed (architecture, features, normalisation, SoC
   references), so the training data is not needed.
2. Predict the SoC of every test cycle and compute the error metrics.
3. Plot the predicted and simulated SoC, one figure per cycle, plus Fig. 12
   for `EXAMPLE_CYCLES` (cycles with an above-average error, to show where
   the estimator errs).

Outputs (results/trained_surrogate/SoC_estimator_testing/):
- metrics_test.csv: MAE, RMSE, max error, R2 and direction violation rate r_dir
  (see `src.Postprocessing.error_metrics.direction_violation_rate`), per test split
  (SoC in [-]).
- <split>/<cycle_id>_<cycle_type>.png: SoC of the dynamic model and of the
  estimator, one figure per test cycle.
- examples_test_id.png (Fig. 12): the same for the selected test_id cycles,
  (a) step and (b) non-uniform step.

Run from the repository root: python -m main.soc_estimator_testing
"""

import csv
import pathlib

import numpy as np

import src.PhysicsModel as pm
from src.Postprocessing import (
    compute_metrics,
    create_subplots,
    figure_legend,
    legend_entry,
    panel_titles,
    read_split,
    save_figure,
    xy_plot,
)
from src.Surrogate.data_handling import LHTESDataset, NormStats, build_split
from src.Surrogate.gru_model import GRUSurrogate
from src.Surrogate.training import load_model, predict

# =============================================================================
# 1. Input data
# =============================================================================

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SURROGATE_DATA_DIR = ROOT_DIR / "results" / "surrogate_data" / "no_sensitive_ranges"
MODEL_PATH = ROOT_DIR / "results" / "trained_surrogate" / "SoC_estimator.pt"
RESULTS_DIR = ROOT_DIR / "results" / "trained_surrogate" / "SoC_estimator_testing"

PCM = pm.PCMParameters.from_YAML(DATA_DIR / "pcm_parameters.yaml")
PHYSICS = pm.EnthalpyFormulation(PCM)

# Evaluation.
TEST_SPLITS = ("test_id", "test_ood")

# Fig. 12: test_id cycles of panels (a) step, (b) non-uniform step.
EXAMPLE_CYCLES = ["cycle_0053", "cycle_0056"]

# =============================================================================
# 2. System & data definition
# =============================================================================

# Trained estimator and everything it was trained with.
model, checkpoint = load_model(MODEL_PATH, GRUSurrogate)
stats = NormStats.from_dict(checkpoint["stats"])
T_cold, T_hot = checkpoint["T_cold"], checkpoint["T_hot"]  # SoC = 0 / 1 [K]
print(
    f"loaded {checkpoint['model_class']} {checkpoint['architecture']} "
    f"(epoch {checkpoint['epoch']}), features {checkpoint['features']}"
)

datasets = {
    split: LHTESDataset(
        build_split(
            read_split(SURROGATE_DATA_DIR, split),
            derived_columns={
                "SoC": lambda columns: PHYSICS.enthalpy_history_to_SoC(
                    columns["H_pcm"], T_cold, T_hot
                )
            },
            features=checkpoint["features"],
            targets=checkpoint["targets"],
            initial_state=checkpoint["initial_state"],
        ),
        stats,
    )
    for split in TEST_SPLITS
}
for split in TEST_SPLITS:
    print(f"{split}: {len(datasets[split])} cycles")

# =============================================================================
# 3. Evaluating the model
# =============================================================================

predictions, metrics = {}, []
for split in TEST_SPLITS:
    predictions[split] = predict(model, datasets[split], stats)
    preds, truths = ([array[:, 0] for array in arrays] for arrays in predictions[split])
    cycles = datasets[split].cycles

    print(f"\n{split}:")
    for cycle, pred, truth in zip(cycles, preds, truths):
        error = np.abs(pred - truth)
        print(
            f"  {cycle['meta']['cycle_id']} ({cycle['meta']['cycle_type']:9s}): "
            f"MAE {error.mean():.4f}, max {error.max():.4f}"
        )

    row = compute_metrics(preds, truths)
    metrics.append({"split": split, **row})
    print(
        f"  all cycles: MAE {row['MAE_mean']:.4f} ± {row['MAE_std']:.4f}, "
        f"RMSE {row['RMSE_mean']:.4f}, max {row['MaxError_max']:.4f}, "
        f"R2 {row['R2_mean']:.4f} (min {row['R2_min']:.4f}), "
        f"r_dir {row['r_dir_mean']:.4f} (max {row['r_dir_max']:.4f})"
    )

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
with open(RESULTS_DIR / "metrics_test.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
    writer.writeheader()
    writer.writerows(metrics)

# =============================================================================
# 4. Plotting results
# =============================================================================

COLORS = {"Dynamic model": "black", "GRU surrogate": "tab:green"}

# --- One figure per test cycle ----------------------------------------------
for split in TEST_SPLITS:
    for cycle, pred, truth in zip(datasets[split].cycles, *predictions[split]):
        fig, _ = xy_plot(
            [cycle["t"] / 3600.0] * 2,
            [100 * truth[:, 0], 100 * pred[:, 0]],
            labels=list(COLORS),
            line_colors=list(COLORS.values()),
            legend_below=True,
            legend_ncols=2,
            legend_offset=0.18,
            xlabel="Time [hours]",
            ylabel="SoC [%]",
        )
        name = f"{cycle['meta']['cycle_id']}_{cycle['meta']['cycle_type']}.png"
        save_figure(fig, RESULTS_DIR / split / name, close=True)

# --- Fig. 12: the test_id cycles EXAMPLE_CYCLES side by side -----------------
by_id = {
    cycle["meta"]["cycle_id"]: (cycle, pred, truth)
    for cycle, pred, truth in zip(datasets["test_id"].cycles, *predictions["test_id"])
}
fig, axes = create_subplots(1, len(EXAMPLE_CYCLES))
for ax, cycle_id in zip(axes, EXAMPLE_CYCLES):
    cycle, pred, truth = by_id[cycle_id]
    xy_plot(
        [cycle["t"] / 3600.0] * 2,
        [100 * truth[:, 0], 100 * pred[:, 0]],
        line_colors=list(COLORS.values()),
        xlabel="Time [hours]",
        ylabel="SoC [%]" if ax is axes[0] else None,
        ax=ax,
    )
panel_titles(axes)
figure_legend(fig, [legend_entry(label, color=color) for label, color in COLORS.items()])
save_figure(fig, RESULTS_DIR / "examples_test_id.png")

print(f"\nresults saved to {RESULTS_DIR}")
