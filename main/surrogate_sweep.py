"""
Surrogate sweep: effect of the monotonicity penalty weight lambda_mono and of
the training-set sampling on the GRU SoC estimator, over several
architectures and random seeds.

Procedure:

1. A GRU is trained as in main/surrogate_training.py for every sampling
   variant (`VARIANTS`), lambda_mono (`LAMBDAS`), architecture
   (`ARCHITECTURES`) and seed (`SEEDS`): 2 x 8 x 5 x 15 = 1200 runs.
2. Every run is evaluated on the test_id and test_ood cycles.
3. The runs are summarised per (variant, lambda_mono): median and IQR over
   the architectures and seeds.
4. The predictions of the best run (lowest validation loss) of each
   (variant, lambda_mono) are kept.

Outputs (results/surrogate_sweep/):
- runs.csv: one row per run: variant, lambda_mono, architecture, seed, best
  epoch, validation loss and its MSE and monotonicity terms.
- cycle_metrics.csv: one row per run and test cycle: MAE, RMSE, MaxError, R2,
  r_dir [-], wrong_motion and wrong_motion_early [-] (the latter over the
  first `EARLY_STEPS` steps).
- best_predictions/<variant>_lam<lambda>_<split>.csv: predicted SoC of every
  cycle of the split (one column per cycle) by the overall-best model of
  that (variant, lambda_mono); the true SoC is in results/surrogate_data.
- sweep_summary.csv: median and IQR of the run-mean MAE and r_dir [SoC %,
  %] per variant, lambda_mono and test split.
- early_share.csv: share of the wrong-direction motion of the test_ood cycles
  that falls in the first `EARLY_STEPS` steps [%], per lambda_mono and seed
  of the best architecture of `SELECTED_VARIANT`.
- lambda_sweep.png (Fig. 11 of the publication): median MAE (bars) and r_dir
  (lines) vs lambda_mono for the test_id (a) and test_ood (b) cycles.
- early_share.png (Fig. 13): the early-window share vs lambda_mono, over the
  seeds of the best architecture, with the overall-best model marked.
- early_trajectories.png (Fig. 14): true and predicted SoC of the cycles
  `TRAJECTORY_CYCLES` for the overall-best models of `TRAJECTORY_LAMBDAS`,
  with the first `EARLY_STEPS` steps enlarged.

Finished runs (in runs.csv) are skipped, so an interrupted sweep can be
restarted.

Run from the repository root: python -m main.surrogate_sweep
"""

import csv
import pathlib
import time

import numpy as np

from src.constants import C_TO_K
import src.PhysicsModel as pm
from src.Postprocessing import (
    bar_plot,
    box_plot,
    compute_metrics,
    create_subplots,
    figure_legend,
    legend_entry,
    load_time_series,
    panel_titles,
    read_splits,
    save_figure,
    save_time_series,
    scatter_plot,
    shared_legend,
    twin_axis,
    xy_plot,
    zoom_window,
)
from src.Surrogate.data_handling import build_datasets
from src.Surrogate.gru_model import GRUSurrogate
from src.Surrogate.loss_function import MSEWithMonotonicity
from src.Surrogate.training import TrainingConfig, load_model, predict, train

# =============================================================================
# 1. Input data
# =============================================================================

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SURROGATE_DATA_DIR = ROOT_DIR / "results" / "surrogate_data"
RESULTS_DIR = ROOT_DIR / "results" / "surrogate_sweep"
PREDICTIONS_DIR = RESULTS_DIR / "best_predictions"


# Training-set variants (folders of SURROGATE_DATA_DIR) and their labels.
VARIANTS = {
    "no_sensitive_ranges": "Uniform",
    "with_sensitive_ranges": "Sensitive",
}
TEST_SPLITS = ("test_id", "test_ood")

# Model inputs and outputs, as in main/surrogate_training.py.
FEATURES = ("T_htf_in", "m_dot", "dT_htf_in")
INITIAL_STATE = ("SoC",)
TARGETS = ("SoC",)

PCM = pm.PCMParameters.from_YAML(DATA_DIR / "pcm_parameters.yaml")
T_M = PCM.Tm - C_TO_K  # [°C], sign of the monotonicity penalty

# Sweep grid.
LAMBDAS = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 100.0]
ARCHITECTURES = [  # (hidden_size, num_layers, lr, batch_size)
    (64, 1, 1e-2, 8),
    (64, 2, 1e-2, 8),
    (128, 2, 1e-3, 4),
    (256, 2, 1e-3, 4),
    (256, 2, 1e-3, 2),
]
SEEDS = list(range(15))
MAX_EPOCHS = 200
PATIENCE = 10

# Analysis.
EARLY_STEPS = 100  # warm-up window [time steps]
SELECTED_VARIANT = "no_sensitive_ranges"  # variant of Figs. 13 and 14
TRAJECTORY_CYCLES = ["cycle_0064", "cycle_0068"]  # test_ood cycles of Fig. 14
TRAJECTORY_LAMBDAS = [0.0, 5.0]

RUN_KEYS = ["variant", "lambda_mono", "hidden_size", "num_layers", "lr", "batch_size", "seed"]


def run_name(variant, lambda_mono, architecture, seed):
    hidden_size, num_layers, lr, batch_size = architecture
    return (
        f"{variant}_lam{lambda_mono:g}_hs{hidden_size}_nl{num_layers}"
        f"_lr{lr:g}_bs{batch_size}_seed{seed}"
    )


def wrong_motion(pred, true):
    """Predicted motion against the true direction, sum_t |dP_t| (r_dir numerator)."""
    d_pred, d_true = np.diff(pred), np.diff(true)
    return float(np.abs(d_pred)[np.sign(d_pred) * np.sign(d_true) < 0].sum())


def cycle_metrics(pred, true):
    """Error metrics of one cycle, with the wrong-direction motion."""
    row = compute_metrics([pred], [true])
    return {
        "MAE": row["MAE_mean"],
        "RMSE": row["RMSE_mean"],
        "MaxError": row["MaxError_max"],
        "R2": row["R2_mean"],
        "r_dir": row["r_dir_mean"],
        "wrong_motion": wrong_motion(pred, true),
        "wrong_motion_early": wrong_motion(pred[:EARLY_STEPS], true[:EARLY_STEPS]),
    }


def prediction_path(variant, lambda_mono, split):
    return PREDICTIONS_DIR / f"{variant}_lam{lambda_mono:g}_{split}.csv"


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append_rows(path, rows):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def true_soc(variant, split, cycle_id):
    """Time [s] and true SoC of one cycle."""
    data = load_time_series(SURROGATE_DATA_DIR / variant / split / f"{cycle_id}.csv")
    return data["t"].astype(float), data["SoC"].astype(float)


# =============================================================================
# 2. & 3. Training and evaluating the models
# =============================================================================

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
runs_path = RESULTS_DIR / "runs.csv"
done = {row["run"]: row for row in read_csv(runs_path)} if runs_path.exists() else {}
checkpoint_path = RESULTS_DIR / "checkpoint_tmp.pt"

for variant in VARIANTS:
    datasets, stats = build_datasets(
        read_splits(SURROGATE_DATA_DIR / variant),
        features=FEATURES,
        targets=TARGETS,
        initial_state=INITIAL_STATE,
    )
    for lambda_mono in LAMBDAS:
        loss_fn = MSEWithMonotonicity(
            FEATURES, TARGETS, stats, lambda_mono=lambda_mono, T_m=T_M
        )
        for architecture in ARCHITECTURES:
            hidden_size, num_layers, lr, batch_size = architecture
            for seed in SEEDS:
                name = run_name(variant, lambda_mono, architecture, seed)
                if name in done:
                    continue
                print(f"\n=== {name} ===")
                config = TrainingConfig(
                    batch_size=batch_size,
                    lr=lr,
                    max_epochs=MAX_EPOCHS,
                    patience=PATIENCE,
                    seed=seed,
                )
                start = time.time()
                history = train(
                    GRUSurrogate,
                    {
                        "n_features": len(FEATURES),
                        "n_initial": len(INITIAL_STATE),
                        "hidden_size": hidden_size,
                        "num_layers": num_layers,
                        "n_targets": len(TARGETS),
                    },
                    datasets,
                    loss_fn,
                    config,
                    checkpoint_path,
                )
                best = min(history, key=lambda row: row["val_loss"])
                model, _ = load_model(checkpoint_path, GRUSurrogate, device=config.torch_device())

                run = {
                    "run": name,
                    "variant": variant,
                    "lambda_mono": lambda_mono,
                    "hidden_size": hidden_size,
                    "num_layers": num_layers,
                    "lr": lr,
                    "batch_size": batch_size,
                    "seed": seed,
                    "best_epoch": best["epoch"],
                    "val_loss": best["val_loss"],
                    "val_mse": best["val_mse"],
                    "val_mono": best["val_mono"],
                    "training_time_min": (time.time() - start) / 60,
                }
                rows, predictions = [], {}
                for split in TEST_SPLITS:
                    preds, truths = predict(
                        model, datasets[split], stats, device=config.torch_device()
                    )
                    predictions[split] = {}
                    for cycle, pred, true in zip(datasets[split].cycles, preds, truths):
                        cycle_id = cycle["meta"]["cycle_id"]
                        predictions[split][cycle_id] = pred[:, 0]
                        rows.append(
                            {
                                "run": name,
                                "split": split,
                                "cycle_id": cycle_id,
                                "cycle_type": cycle["meta"]["cycle_type"],
                                **cycle_metrics(pred[:, 0], true[:, 0]),
                            }
                        )

                # Keep the predictions of the best model of this
                # (variant, lambda_mono) so far.
                rivals = [
                    float(row["val_loss"])
                    for row in done.values()
                    if row["variant"] == variant and float(row["lambda_mono"]) == lambda_mono
                ]
                if not rivals or run["val_loss"] < min(rivals):
                    for split, by_cycle in predictions.items():
                        cycle = datasets[split].cycles[0]
                        save_time_series(
                            prediction_path(variant, lambda_mono, split),
                            t=cycle["t"],
                            **by_cycle,
                        )

                append_rows(RESULTS_DIR / "cycle_metrics.csv", rows)
                append_rows(runs_path, [run])
                done[name] = {key: str(value) for key, value in run.items()}
checkpoint_path.unlink(missing_ok=True)

# =============================================================================
# 4. Summaries
# =============================================================================

runs = read_csv(RESULTS_DIR / "runs.csv")
for run in runs:
    run["lambda_mono"] = float(run["lambda_mono"])
    run["seed"] = int(run["seed"])
    run["val_loss"] = float(run["val_loss"])
    run["architecture"] = (
        int(run["hidden_size"]),
        int(run["num_layers"]),
        float(run["lr"]),
        int(run["batch_size"]),
    )
runs_by_name = {run["run"]: run for run in runs}

# Per run and split: mean over the cycles [SoC %, %], and the wrong-direction
# motion summed over the cycles.
per_run = {}
for row in read_csv(RESULTS_DIR / "cycle_metrics.csv"):
    entry = per_run.setdefault((row["run"], row["split"]), {"MAE": [], "r_dir": [], "N": 0.0, "N_early": 0.0})
    entry["MAE"].append(100.0 * float(row["MAE"]))
    entry["r_dir"].append(100.0 * float(row["r_dir"]))
    entry["N"] += float(row["wrong_motion"])
    entry["N_early"] += float(row["wrong_motion_early"])


def quartiles(values):
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return median, q1, q3


summary = {}  # (variant, lambda, split) -> {"MAE": (median, q1, q3), "r_dir": ...}
for variant in VARIANTS:
    for lambda_mono in LAMBDAS:
        names = [r["run"] for r in runs if r["variant"] == variant and r["lambda_mono"] == lambda_mono]
        for split in TEST_SPLITS:
            entry = {"n_runs": len(names)}
            for metric in ("MAE", "r_dir"):
                entry[metric] = quartiles(
                    [np.nanmean(per_run[(name, split)][metric]) for name in names]
                )
            summary[(variant, lambda_mono, split)] = entry

with open(RESULTS_DIR / "sweep_summary.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "variant", "lambda_mono", "split", "n_runs",
            "MAE_median [SoC %]", "MAE_q1 [SoC %]", "MAE_q3 [SoC %]",
            "r_dir_median [%]", "r_dir_q1 [%]", "r_dir_q3 [%]",
        ]
    )
    for (variant, lambda_mono, split), entry in summary.items():
        writer.writerow(
            [variant, f"{lambda_mono:g}", split, entry["n_runs"]]
            + [f"{v:.4f}" for v in entry["MAE"] + entry["r_dir"]]
        )

# Overall-best model of each (variant, lambda_mono): lowest validation loss.
best_runs = {
    (variant, lambda_mono): min(
        (r for r in runs if r["variant"] == variant and r["lambda_mono"] == lambda_mono),
        key=lambda r: r["val_loss"],
    )
    for variant in VARIANTS
    for lambda_mono in LAMBDAS
}

# Share of the test_ood wrong-direction motion in the first EARLY_STEPS steps,
# over the seeds of the best architecture of SELECTED_VARIANT.
early_share = {}  # lambda -> {seed: share [%]}
for lambda_mono in LAMBDAS:
    best = best_runs[(SELECTED_VARIANT, lambda_mono)]
    early_share[lambda_mono] = {}
    for run in runs:
        if (
            run["variant"] == SELECTED_VARIANT
            and run["lambda_mono"] == lambda_mono
            and run["architecture"] == best["architecture"]
        ):
            entry = per_run[(run["run"], "test_ood")]
            early_share[lambda_mono][run["seed"]] = 100.0 * entry["N_early"] / entry["N"]

with open(RESULTS_DIR / "early_share.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["lambda_mono", "hidden_size", "num_layers", "lr", "batch_size", "seed", "share [%]", "overall_best"])
    for lambda_mono, shares in early_share.items():
        best = best_runs[(SELECTED_VARIANT, lambda_mono)]
        for seed, share in sorted(shares.items()):
            writer.writerow(
                [f"{lambda_mono:g}", *best["architecture"], seed, f"{share:.4f}", int(seed == best["seed"])]
            )

print("median MAE [SoC %] / r_dir [%] (test_id | test_ood):")
for variant, label in VARIANTS.items():
    for lambda_mono in LAMBDAS:
        a, b = (summary[(variant, lambda_mono, s)] for s in TEST_SPLITS)
        print(
            f"  {label:9s} lambda {lambda_mono:5g}: {a['MAE'][0]:.3f} / {a['r_dir'][0]:.3f}"
            f" | {b['MAE'][0]:.3f} / {b['r_dir'][0]:.3f}"
        )
print("early-window share of test_ood wrong-direction motion [%], median over seeds:")
for lambda_mono, shares in early_share.items():
    best = best_runs[(SELECTED_VARIANT, lambda_mono)]
    print(
        f"  lambda {lambda_mono:5g}: {np.median(list(shares.values())):.2f}"
        f" (best model: {best['run']}, {shares[best['seed']]:.2f})"
    )

# =============================================================================
# 5. Plotting results
# =============================================================================

MAE_COLOR, MAE_EDGE, R_DIR_COLOR = "#9ecae1", "#08519c", "#1b7837"
HATCHES = {"no_sensitive_ranges": None, "with_sensitive_ranges": "//"}
LINESTYLES = {"no_sensitive_ranges": "-", "with_sensitive_ranges": "--"}
MARKERS = {"no_sensitive_ranges": "o", "with_sensitive_ranges": "s"}
LAMBDA_COLORS = {0.0: "tab:blue", 5.0: "tab:green"}


def spread(stats):
    """(2, n) lower / upper distances of the quartiles from the median."""
    median, q1, q3 = (np.array(v) for v in zip(*stats))
    return median, np.vstack([median - q1, q3 - median])


# Fig. 11: median MAE (bars) and r_dir (lines) vs lambda_mono.
fig, axes = create_subplots(1, 2, panel_width=1.2, wspace=0.08)
positions = np.arange(len(LAMBDAS))
for ax, split in zip(axes, TEST_SPLITS):
    heights, errors, lines, line_errors = [], [], [], []
    for variant in VARIANTS:
        median, error = spread([summary[(variant, lam, split)]["MAE"] for lam in LAMBDAS])
        heights.append(median)
        errors.append(error)
        median, error = spread([summary[(variant, lam, split)]["r_dir"] for lam in LAMBDAS])
        lines.append(median)
        line_errors.append(error)
    bar_plot(
        LAMBDAS,
        heights,
        labels=[f"{label} - MAE" for label in VARIANTS.values()],
        bar_colors=[MAE_COLOR] * len(VARIANTS),
        edgecolors=[MAE_EDGE] * len(VARIANTS),
        hatches=list(HATCHES.values()),
        errors=errors,
        xlabel=r"$\lambda_{mono}$ [-]",
        ylabel="MAE [SoC %]",
        ax=ax,
    )
    twin = twin_axis(ax, left_color=MAE_EDGE, right_color=R_DIR_COLOR)
    xy_plot(
        [positions + nudge for nudge in (-0.06, 0.06)],
        lines,
        labels=[f"{label} - " + r"$r_{dir}$" for label in VARIANTS.values()],
        line_colors=[R_DIR_COLOR] * len(VARIANTS),
        linestyles=list(LINESTYLES.values()),
        markers=list(MARKERS.values()),
        yerr=line_errors,
        ylabel=r"$r_{dir}$ [%]",
        grid=False,
        ax=twin,
    )
    twin.get_legend().remove()
    ax.set_ylim(bottom=0.0)
    twin.set_ylim(bottom=0.0)
panel_titles(axes)
handles = axes[0].get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
figure_legend(fig, handles, ncols=4)
save_figure(fig, RESULTS_DIR / "lambda_sweep.png")

# Fig. 13: early-window share of the wrong-direction motion.
fig, ax = create_subplots()
box_plot(
    LAMBDAS,
    [list(early_share[lam].values()) for lam in LAMBDAS],
    color="tab:green",
    xlabel=r"$\lambda_{mono}$ [-]",
    ylabel="Wrong-direction motion share [%]",
    ax=ax,
)
scatter_plot(
    positions,
    [early_share[lam][best_runs[(SELECTED_VARIANT, lam)]["seed"]] for lam in LAMBDAS],
    marker="*",
    markersize=12,
    label="Overall-best model (validation loss)",
    ax=ax,
)
ax.set_ylim(bottom=0.0)
shared_legend(fig, [ax])
save_figure(fig, RESULTS_DIR / "early_share.png")

# Fig. 14: trajectories of the overall-best models, first steps enlarged.
fig, axes = create_subplots(
    len(TRAJECTORY_CYCLES),
    2,
    panel_width=1.2,
    panel_height=0.7,
    wspace=0.04,
    sharex="col",
    gridspec_kw={"width_ratios": [3.3, 1.15]},
)
predictions = {
    lam: load_time_series(prediction_path(SELECTED_VARIANT, lam, "test_ood"))
    for lam in TRAJECTORY_LAMBDAS
}
for (ax, ax_zoom), cycle_id in zip(axes, TRAJECTORY_CYCLES):
    t, soc = true_soc(SELECTED_VARIANT, "test_ood", cycle_id)
    hours = t / 3600.0
    curves = [100.0 * soc] + [100.0 * predictions[lam][cycle_id] for lam in TRAJECTORY_LAMBDAS]
    line_colors = ["black"] + [LAMBDA_COLORS[lam] for lam in TRAJECTORY_LAMBDAS]
    for axis in (ax, ax_zoom):
        xy_plot([hours] * len(curves), curves, line_colors=line_colors, ax=axis)
    zoom_window(ax, ax_zoom, (hours[0], hours[EARLY_STEPS - 1]))
    ax.set_ylabel("SoC [%]")
panel_titles(axes[:, 0])
axes[0, 1].set_title(f"First {EARLY_STEPS} steps")
axes[-1, 0].set_xlabel("Time [h]")
axes[-1, 1].set_xlabel("Time [h]")
figure_legend(
    fig,
    [legend_entry("Dynamic model", color="black")]
    + [
        legend_entry(
            rf"$\lambda_{{mono}}$ = {lam:g}, best model (seed {best_runs[(SELECTED_VARIANT, lam)]['seed']})",
            color=LAMBDA_COLORS[lam],
        )
        for lam in TRAJECTORY_LAMBDAS
    ],
)
save_figure(fig, RESULTS_DIR / "early_trajectories.png")

print(f"results saved to {RESULTS_DIR}")
