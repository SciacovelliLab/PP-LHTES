"""
Surrogate training: train the GRU SoC estimator on the simulated cycles of
main/training_data_generation.py and evaluate it on every split.

Procedure:

1. Load the cycles and normalise them with the training-split statistics.
2. Train the GRU (Adam, early stopping on the validation loss). The loss is
   the MSE plus a monotonicity penalty weighted by `LAMBDA_MONO`: the SoC
   must rise when T_htf_in > T_m and fall when T_htf_in < T_m.
3. Evaluate the best model on every split.

The settings are those of the published estimator (uniform sampling,
architecture 3 of Table 4, lambda_mono = 5).

Outputs (results/trained_surrogate/):
- SoC_estimator.pt: best model checkpoint (weights, model class and
  architecture, feature, initial-state and target names, normalisation
  statistics, training settings, `lambda_mono`, `T_m`, SoC references);
  reload it with `src.Surrogate.training.load_model`. A re-run replaces the
  pretrained estimator of the publication.
- training_history.csv: total, MSE and monotonicity losses per epoch.
- metrics.csv: MAE, RMSE, max error, R2 and direction violation rate r_dir
  (see `src.Postprocessing.error_metrics.direction_violation_rate`), per split
  and target.
- learning_curve.png: training and validation loss over the epochs (and the
  training MSE and monotonicity terms if `LAMBDA_MONO > 0`).

The figures of the test splits (Fig. 12 of the publication and one per
cycle) are made by `main/soc_estimator_testing.py`.

Run from the repository root: python -m main.surrogate_training
"""

import csv
import pathlib
import time

from src.constants import C_TO_K
import src.PhysicsModel as pm
from src.Postprocessing import (
    compute_metrics,
    read_splits,
    save_figure,
    save_time_series,
    xy_plot,
)
from src.Surrogate.data_handling import build_datasets
from src.Surrogate.gru_model import GRUSurrogate
from src.Surrogate.loss_function import MSEWithMonotonicity
from src.Surrogate.training import (
    TrainingConfig,
    load_model,
    predict,
    train,
)

# =============================================================================
# 1. Input data
# =============================================================================

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
# Simulated cycles (main/training_data_generation.py): no_sensitive_ranges for
# uniform sampling, with_sensitive_ranges for sensitivity-based sampling.
SURROGATE_DATA_DIR = ROOT_DIR / "results" / "surrogate_data" / "no_sensitive_ranges"
RESULTS_DIR = ROOT_DIR / "results" / "trained_surrogate"
CHECKPOINT_PATH = RESULTS_DIR / "SoC_estimator.pt"


# Model inputs and outputs (columns of the cycle CSVs; `dT_htf_in` is
# derived).
FEATURES = ("T_htf_in", "m_dot", "dT_htf_in")
INITIAL_STATE = ("SoC",)  # value at t = 0, initialises the GRU hidden state
TARGETS = ("SoC",)

# SoC reference temperatures of the cycles (T_COLD, T_HOT of
# main/training_data_generation.py), stored in the checkpoint.
PCM = pm.PCMParameters.from_YAML(DATA_DIR / "pcm_parameters.yaml")
T_COLD, T_HOT = 10.0 + C_TO_K, 150.0 + C_TO_K  # SoC = 0 / SoC = 1 [K]

# Model and hyper-parameters (best run of a seed-controlled grid search). Any
# model with the same interface can replace `GRUSurrogate`; see
# src/Surrogate/training.py.
MODEL_CLASS = GRUSurrogate
ARCHITECTURE = {
    "n_features": len(FEATURES),
    "n_initial": len(INITIAL_STATE),
    "hidden_size": 256,
    "num_layers": 2,
    "n_targets": len(TARGETS),
}
config = TrainingConfig(
    batch_size=2,
    lr=1e-3,
    max_epochs=200,
    patience=10,
    seed=0,
)

# Monotonicity penalty: the SoC must rise when T_htf_in > T_M and fall when
# T_htf_in < T_M (0: MSE only).
LAMBDA_MONO = 5.0
T_M = PCM.Tm - C_TO_K  # [°C]

# =============================================================================
# 2. System & data definition
# =============================================================================

datasets, stats = build_datasets(
    read_splits(SURROGATE_DATA_DIR),
    features=FEATURES,
    targets=TARGETS,
    initial_state=INITIAL_STATE,
)
for split, dataset in datasets.items():
    print(f"{split}: {len(dataset)} cycles")

# =============================================================================
# 3. Training and evaluating the model
# =============================================================================

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
device = config.torch_device()
print(f"\ntraining on {device}, lambda_mono = {LAMBDA_MONO}, T_m = {T_M:.1f} °C")

loss_fn = MSEWithMonotonicity(
    FEATURES, TARGETS, stats, lambda_mono=LAMBDA_MONO, T_m=T_M
)

start = time.time()
history = train(
    MODEL_CLASS,
    ARCHITECTURE,
    datasets,
    loss_fn,
    config,
    CHECKPOINT_PATH,
    checkpoint_info={  # what is needed to use the model later
        "features": list(FEATURES),
        "targets": list(TARGETS),
        "initial_state": list(INITIAL_STATE),
        "stats": stats.to_dict(),
        "lambda_mono": float(LAMBDA_MONO),
        "T_m": float(T_M),
        "T_cold": float(T_COLD),
        "T_hot": float(T_HOT),
    },
)
print(f"training time: {(time.time() - start) / 60:.1f} min\n")
save_time_series(
    RESULTS_DIR / "training_history.csv",
    **{key: [row[key] for row in history] for key in history[0]},
)

model, checkpoint = load_model(CHECKPOINT_PATH, MODEL_CLASS, device=device)
print(f"best model: epoch {checkpoint['epoch']}, val loss {checkpoint['val_loss']:.6f}")

predictions, metrics = {}, []
for split, dataset in datasets.items():
    predictions[split] = predict(model, dataset, stats, device=device)
    for k, target in enumerate(TARGETS):
        preds, truths = (
            [array[:, k] for array in arrays] for arrays in predictions[split]
        )
        row = compute_metrics(preds, truths)
        metrics.append({"split": split, "target": target, **row})
        print(
            f"{split:9s} {target}: MAE {row['MAE_mean']:.4f} ± {row['MAE_std']:.4f}, "
            f"RMSE {row['RMSE_mean']:.4f}, max {row['MaxError_max']:.4f}, "
            f"R2 {row['R2_mean']:.4f} (min {row['R2_min']:.4f}), "
            f"r_dir {row['r_dir_mean']:.4f} (max {row['r_dir_max']:.4f})"
        )

with open(RESULTS_DIR / "metrics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
    writer.writeheader()
    writer.writerows(metrics)

# =============================================================================
# 4. Plotting results
# =============================================================================

epochs = [row["epoch"] for row in history]
curves = {"training": "train_loss", "validation": "val_loss"}
if LAMBDA_MONO > 0:
    curves.update({"training MSE": "train_mse", "training monotonicity": "train_mono"})
fig, _ = xy_plot(
    [epochs] * len(curves),
    [[row[key] for row in history] for key in curves.values()],
    labels=list(curves),
    xlabel="Epoch [-]",
    ylabel="Loss [-]",
    yscale="log",
)
save_figure(fig, RESULTS_DIR / "learning_curve.png")

print(f"results saved to {RESULTS_DIR}")
