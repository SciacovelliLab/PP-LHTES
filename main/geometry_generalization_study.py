"""
Geometry generalization study: how well does the pretrained GRU SoC
estimator, trained on the reference store only, estimate the SoC of stores
with another plate length L_PP and PCM layer thickness delta_PCM?

Procedure:

1. For every (L_PP, delta_PCM) of the grid, the number of PCM layers N_PCM is
   chosen to meet `CAPACITY_TARGET` (between 10 and 150 °C), as in
   main/geometry_parameters_study.py. Geometries more than `CAPACITY_TOL`
   off the target are skipped. The reference store (`REFERENCE_LENGTH`,
   `REFERENCE_SPACING`, `REFERENCE_N_LAYERS`) is always included.
2. The test cycles `TEST_CYCLES` are simulated with every geometry with the dynamic model.
3. The estimator predicts each cycle once (its inputs do not depend on the
   geometry) and is compared with the simulated SoC of every geometry.
4. The mean MAE per test split is shown as a heatmap over (delta_PCM, L_PP).

Outputs (results/geometry_generalization/):
- trajectories/L<L>m_d<delta>mm_<cycle number>.csv: one file per geometry and
  cycle, with the geometry (variant_name, is_baseline, length_m,
  pcm_thickness_mm, n_pcm_layers), the cycle (cycle_id, split), the time
  series time_s, time_h, T_htf_in_C, SoC_true (dynamic model), SoC_pred
  (estimator), SoC_abs_error [-], and the cycle metrics MAE, RMSE, MaxError,
  R2 [-] repeated on every row.
- geometries.csv: L_PP, delta_PCM, N_PCM and storage capacity of every
  feasible geometry (and of the reference case).
- metrics.csv: MAE, RMSE, MaxError, R2 [-] per geometry and cycle.
- mae_test_id.csv, mae_test_ood.csv: the cycle-averaged MAE maps [SoC %].
- mae_heatmap.png (Fig. 15 of the publication): the MAE maps of the
  test_id (a) and test_ood (b) cycles.
- soc_trajectories.png (Fig. 16): SoC over time for several thicknesses at
  the reference length, one panel per cycle in `PLOT_CYCLES`.

Finished cases are read back instead of rerun, so an interrupted run can be
restarted. Delete the trajectories folder to rerun everything.

Run from the repository root: python -m main.geometry_generalization_study
"""

import csv
import dataclasses
import pathlib
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from src.constants import C_TO_K
import src.PhysicsModel as pm
from src.Postprocessing import (
    colors,
    create_subplots,
    cycle_metrics,
    figure_legend,
    heatmap_plot,
    legend_entry,
    panel_titles,
    read_cycle,
    read_split,
    save_figure,
    save_sweep_result,
    scatter_plot,
    shared_colorbar,
    shared_legend,
    xy_plot,
)
from src.Surrogate.data_handling import (
    LHTESDataset,
    NormStats,
    build_split,
)
from src.Surrogate.gru_model import GRUSurrogate
from src.Surrogate.training import load_model, predict

# =============================================================================
# 1. Input data
# =============================================================================

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SURROGATE_DATA_DIR = ROOT_DIR / "results" / "surrogate_data" / "no_sensitive_ranges"
MODEL_PATH = ROOT_DIR / "results" / "trained_surrogate" / "SoC_estimator.pt"
RESULTS_DIR = ROOT_DIR / "results" / "geometry_generalization"
TRAJECTORIES_DIR = RESULTS_DIR / "trajectories"


# Test cycles, per split (cycle ids of SURROGATE_DATA_DIR/<split>/).
TEST_CYCLES = {
    "test_id": ["cycle_0053", "cycle_0056"],  # step, non-uniform step
    "test_ood": ["cycle_0063", "cycle_0064", "cycle_0068"],  # sine, sine, ramp
}

# Swept geometry parameters (plain floats: the reference values below must
# compare equal to grid points).
LENGTHS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]  # L_PP [m]
SPACINGS = [5e-3, 10e-3, 20e-3, 30e-3, 40e-3, 50e-3]  # delta_PCM [m]

# Reference case (hardcoded): the store of data/pillow_plate_geometry.yaml,
# i.e. the one the estimator was trained on. Always run with this N_PCM; it
# is not subject to the capacity screening below.
REFERENCE_LENGTH = 1.0  # [m]
REFERENCE_SPACING = 40e-3  # [m]
REFERENCE_N_LAYERS = 11  # [-]

# Capacity screening (as in main/geometry_parameters_study.py).
J_TO_KWH = 1.0 / 3.6e6
CAPACITY_TARGET = 25.0  # [kWh]
CAPACITY_TOL = 0.10  # relative, +-10 %
N_LAYERS_MIN, N_LAYERS_MAX = 2, 100
T_COLD, T_HOT = 10.0 + C_TO_K, 150.0 + C_TO_K  # capacity temperature window [K]

# Figures.
PLOT_CYCLES = ["cycle_0053", "cycle_0056", "cycle_0068", "cycle_0063"]  # panels (a)-(d)
PLOT_SPACINGS = [10e-3, 20e-3, 30e-3, 40e-3, 50e-3]  # [m], at REFERENCE_LENGTH

# Solver settings (as in the parametric studies).
DT = 30.0  # initial/maximum time step [s]
TOL = 1e-3  # relative error tolerance of the adaptive time stepping [-]
DX = 33.3e-3  # axial cell length [m]
DY = 0.05e-3  # PCM node spacing [m]
N_WORKERS = 12

# =============================================================================
# 2. System & model definition
# =============================================================================
# Defined at module level so that every worker process builds the same models.

base_geometry_params = pm.PillowPlateGeometryParameters.from_YAML(
    DATA_DIR / "pillow_plate_geometry.yaml"
)
pcm = pm.PCMParameters.from_YAML(DATA_DIR / "pcm_parameters.yaml")
htf = pm.HTFParameters.from_YAML(DATA_DIR / "htf_parameters.yaml")
wall = pm.WallParameters.from_YAML(DATA_DIR / "wall_parameters.yaml")
physics = pm.EnthalpyFormulation(pcm)


def make_geometry(length, spacing, n_layers):
    """Pillow-plate geometry with the base parameters and the given sizes."""
    params = dataclasses.replace(
        base_geometry_params,
        length=float(length),
        spacing=float(spacing),
        n_pcm_layers=int(n_layers),
    )
    params.validate()
    return pm.PillowPlateGeometry(params)


def storage_capacity(geometry):
    """Latent + sensible capacity between T_COLD and T_HOT [kWh]."""
    volume = geometry.pcm_cross_section * geometry.params.length  # [m3]
    return (
        volume
        * (
            pcm.rho_s * pcm.Lh
            + pcm.cp_s * pcm.rho_s * (pcm.Tm - T_COLD)
            + pcm.cp_l * pcm.rho_l * (T_HOT - pcm.Tm)
        )
        * J_TO_KWH
    )


def select_layers(length, spacing):
    """N_PCM that meets the capacity target, or None if it is infeasible.

    Q is affine in N_PCM, so Q at two N values gives the continuous solution
    of Q(N) = CAPACITY_TARGET exactly; it is rounded to the nearest integer
    (as in main/geometry_parameters_study.py).

    Returns:
        tuple[int, float] or None: (N_PCM, capacity [kWh]).
    """
    q_min = storage_capacity(make_geometry(length, spacing, N_LAYERS_MIN))
    q_next = storage_capacity(make_geometry(length, spacing, N_LAYERS_MIN + 1))
    n_continuous = N_LAYERS_MIN + (CAPACITY_TARGET - q_min) / (q_next - q_min)
    n_layers = int(round(n_continuous))
    if not N_LAYERS_MIN <= n_layers <= N_LAYERS_MAX:
        return None
    capacity = storage_capacity(make_geometry(length, spacing, n_layers))
    if abs(capacity - CAPACITY_TARGET) / CAPACITY_TARGET > CAPACITY_TOL:
        return None
    return n_layers, capacity


def variant_name(length, spacing):
    return f"L{length:g}m_d{1e3 * spacing:g}mm"


def trajectory_path(length, spacing, cycle_id):
    number = cycle_id.split("_")[-1]
    return TRAJECTORIES_DIR / f"{variant_name(length, spacing)}_{number}.csv"


def is_reference(length, spacing):
    return length == REFERENCE_LENGTH and spacing == REFERENCE_SPACING


# =============================================================================
# 3. Running the model
# =============================================================================


def run_case(length, spacing, n_layers, split, cycle_id, T_cold, T_hot):
    """SoC of one geometry over one test cycle, on the cycle's time grid."""
    columns, _ = read_cycle(SURROGATE_DATA_DIR / split / f"{cycle_id}.csv")
    t = columns["t"]

    geometry = make_geometry(length, spacing, n_layers)
    mesh = pm.UniformMeshPseudo2D(dx=DX, dy=DY)
    model = pm.LHTESModel(geometry, physics, htf, wall, mesh, dt=DT)
    result = model.solve(
        T_pcm_0=columns["T_pcm_0"][0] + C_TO_K,
        melt_fraction_0=columns["melt_fraction_0"][0],
        total_time=t[-1],
        operating_conditions=pm.SystemOperatingConditions(
            mass_flow=(columns["m_dot"], t),
            T_htf_in=(columns["T_htf_in"] + C_TO_K, t),
            T_cold=T_cold,
            T_hot=T_hot,
        ),
        adaptive_time_step=True,
        tol=TOL,
    )
    return np.interp(t, result.t, result.soc)


def save_trajectory(path, info, cycle, soc_pred, soc_true):
    """Write one geometry/cycle case (see the module docstring)."""
    metrics = cycle_metrics(soc_pred, soc_true)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [*info, "time_s", "time_h", "T_htf_in_C", "SoC_true", "SoC_pred",
             "SoC_abs_error", *metrics]
        )
        constant = [*info.values()]
        for t, T_in, pred, true in zip(cycle["t"], cycle["T_htf_in"], soc_pred, soc_true):
            writer.writerow(
                [*constant, t, t / 3600.0, T_in, true, pred, abs(pred - true),
                 *metrics.values()]
            )
    return metrics


def load_trajectory(path):
    """N_PCM and SoC of the dynamic model from a finished trajectory CSV."""
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return int(data["n_pcm_layers"][0]), data["SoC_true"].astype(float)


if __name__ == "__main__":
    # --- Estimator and its predictions of the test cycles ---------------------
    model, checkpoint = load_model(MODEL_PATH, GRUSurrogate)
    stats = NormStats.from_dict(checkpoint["stats"])
    T_cold, T_hot = checkpoint["T_cold"], checkpoint["T_hot"]  # SoC = 0 / 1 [K]

    # SoC recomputed from the mean PCM enthalpy for the estimator's references.
    derived_columns = {
        "SoC": lambda columns: physics.enthalpy_history_to_SoC(
            columns["H_pcm"], T_cold, T_hot
        )
    }
    cycles = {}  # cycle_id -> cycle dict (with "pred", the estimated SoC [-])
    for split, cycle_ids in TEST_CYCLES.items():
        selected = [
            cycle
            for cycle in build_split(
                read_split(SURROGATE_DATA_DIR, split),
                derived_columns=derived_columns,
                features=checkpoint["features"],
                targets=checkpoint["targets"],
                initial_state=checkpoint["initial_state"],
            )
            if cycle["meta"]["cycle_id"] in cycle_ids
        ]
        predictions, _ = predict(model, LHTESDataset(selected, stats), stats)
        for cycle, pred in zip(selected, predictions):
            cycles[cycle["meta"]["cycle_id"]] = {**cycle, "pred": pred[:, 0]}
    missing = {c for ids in TEST_CYCLES.values() for c in ids} - set(cycles)
    if missing:
        raise FileNotFoundError(
            f"test cycles not found in {SURROGATE_DATA_DIR}: {sorted(missing)}"
        )

    # --- Capacity screening -----------------------------------------------------
    geometries = {}  # (L, delta) -> (N_PCM, capacity [kWh]); feasible only
    for length in LENGTHS:
        for spacing in SPACINGS:
            if is_reference(length, spacing):
                continue  # hardcoded below
            selection = select_layers(length, spacing)
            if selection is not None:
                geometries[(length, spacing)] = selection
    n_feasible = len(geometries)
    reference_capacity = storage_capacity(
        make_geometry(REFERENCE_LENGTH, REFERENCE_SPACING, REFERENCE_N_LAYERS)
    )
    geometries[(REFERENCE_LENGTH, REFERENCE_SPACING)] = (
        REFERENCE_N_LAYERS,
        reference_capacity,
    )
    print(
        f"capacity target {CAPACITY_TARGET:g} kWh +-{100 * CAPACITY_TOL:g} %: "
        f"{n_feasible} of {len(LENGTHS) * len(SPACINGS) - 1} geometries are feasible; "
        f"reference case N = {REFERENCE_N_LAYERS}, {reference_capacity:.2f} kWh"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "geometries.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["L_PP [m]", "delta_PCM [mm]", "N_PCM [-]", "Q [kWh]"])
        for (length, spacing), (n_layers, capacity) in geometries.items():
            writer.writerow([length, 1e3 * spacing, n_layers, f"{capacity:.4g}"])

    # --- Dynamic model of every geometry and cycle ----------------------------
    cases = [
        (length, spacing, n_layers, split, cycle_id)
        for (length, spacing), (n_layers, _) in geometries.items()
        for split, cycle_ids in TEST_CYCLES.items()
        for cycle_id in cycle_ids
    ]
    soc_true = {}  # (L, delta, cycle_id) -> SoC [-]; failed cases are missing
    todo = []
    for case in cases:
        length, spacing, n_layers, _, cycle_id = case
        path = trajectory_path(length, spacing, cycle_id)
        if path.exists():
            n_layers_saved, soc = load_trajectory(path)
            if n_layers_saved == n_layers and len(soc) == len(cycles[cycle_id]["t"]):
                soc_true[(length, spacing, cycle_id)] = soc
                continue
        todo.append(case)  # missing, or saved for another geometry: (re)run
    todo.sort(key=lambda case: -case[1])  # thick plates are the slowest
    print(f"{len(cases) - len(todo)} cases already done, running {len(todo)} on {N_WORKERS} workers")

    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(run_case, *case, T_cold, T_hot): case for case in todo}
        for n, future in enumerate(as_completed(futures), start=1):
            length, spacing, n_layers, split, cycle_id = futures[future]
            label = f"{variant_name(length, spacing)} (N = {n_layers}), {cycle_id}"
            try:
                soc = future.result()
            except Exception as error:  # keep going; the case stays blank
                print(f"[{n}/{len(todo)}] FAILED: {label}: {error}")
                continue
            soc_true[(length, spacing, cycle_id)] = soc
            info = {
                "variant_name": variant_name(length, spacing),
                "is_baseline": is_reference(length, spacing),
                "cycle_id": cycle_id,
                "split": split,
                "length_m": length,
                "pcm_thickness_mm": 1e3 * spacing,
                "n_pcm_layers": n_layers,
            }
            cycle = cycles[cycle_id]
            metrics = save_trajectory(
                trajectory_path(length, spacing, cycle_id), info, cycle, cycle["pred"], soc
            )
            print(f"[{n}/{len(todo)}] done: {label}, MAE {metrics['MAE']:.4f}")

    # --- Error metrics ---------------------------------------------------------
    metric_rows = []
    for (length, spacing, cycle_id), soc in soc_true.items():
        metric_rows.append(
            {
                "L_PP [m]": length,
                "delta_PCM [mm]": 1e3 * spacing,
                "N_PCM [-]": geometries[(length, spacing)][0],
                "cycle_id": cycle_id,
                "split": cycles[cycle_id]["meta"]["split"],
                **cycle_metrics(cycles[cycle_id]["pred"], soc),
            }
        )
    metric_rows.sort(key=lambda r: (r["L_PP [m]"], r["delta_PCM [mm]"], r["cycle_id"]))
    with open(RESULTS_DIR / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    mae_maps = {}  # split -> (L, delta) cycle-averaged MAE [SoC %]
    for split, cycle_ids in TEST_CYCLES.items():
        mae = np.full((len(LENGTHS), len(SPACINGS), len(cycle_ids)), np.nan)
        for j, length in enumerate(LENGTHS):
            for i, spacing in enumerate(SPACINGS):
                for k, cycle_id in enumerate(cycle_ids):
                    soc = soc_true.get((length, spacing, cycle_id))
                    if soc is not None:
                        mae[j, i, k] = np.abs(cycles[cycle_id]["pred"] - soc).mean()
        with warnings.catch_warnings():  # infeasible geometries stay nan
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mae_maps[split] = 100.0 * np.nanmean(mae, axis=2)
        save_sweep_result(
            1e3 * np.asarray(SPACINGS),
            LENGTHS,
            mae_maps[split],
            RESULTS_DIR / f"mae_{split}.csv",
            x_name="delta_PCM [mm]",
            y_name="L_PP [m]",
            z_name=f"MAE (mean over {split} cycles) [SoC %]",
        )
        reference = mae_maps[split][
            LENGTHS.index(REFERENCE_LENGTH), SPACINGS.index(REFERENCE_SPACING)
        ]
        print(f"{split}: MAE {np.nanmin(mae_maps[split]):.2f}-{np.nanmax(mae_maps[split]):.2f} %, "
              f"reference geometry {reference:.2f} %")

    # --- Figures -------------------------------------------------------------
    D_LABEL = r"$\delta_{PCM}$ [mm]"

    # MAE maps of the test_id (a) and test_ood (b) cycles, one colour scale.
    vmin = min(np.nanmin(m) for m in mae_maps.values())
    vmax = max(np.nanmax(m) for m in mae_maps.values())
    fig, axes = create_subplots(1, 2, sharey=True, panel_width=0.85, panel_height=0.8)
    for ax, split in zip(axes, TEST_CYCLES):
        heatmap_plot(
            1e3 * np.asarray(SPACINGS),
            LENGTHS,
            mae_maps[split],
            xlabel=D_LABEL,
            ylabel=r"$L_{PP}$ [m]" if ax is axes[0] else None,
            missing_color="#eeeeee",  # screened-out geometries
            vmin=vmin,
            vmax=vmax,
            colorbar=False,
            yticks=LENGTHS,
            ax=ax,
        )
        scatter_plot(
            1e3 * REFERENCE_SPACING,
            REFERENCE_LENGTH,
            marker="*",
            markersize=18,
            label="Original configuration",
            ax=ax,
        )
    panel_titles(axes)
    shared_colorbar(fig, axes, label="MAE [SoC %]")
    shared_legend(fig, axes)
    save_figure(fig, RESULTS_DIR / "mae_heatmap.png")

    # SoC over time for PLOT_SPACINGS at the reference length, one panel per
    # cycle of PLOT_CYCLES: dynamic model (solid) and estimator (dashed).
    line_colors = list(colors(len(PLOT_SPACINGS)))
    fig, axes = create_subplots(2, 2, sharex=True, panel_height=0.75)
    for k, (ax, cycle_id) in enumerate(zip(axes.flat, PLOT_CYCLES)):
        cycle = cycles[cycle_id]
        curves = [
            (soc_true[(REFERENCE_LENGTH, d, cycle_id)], color)
            for d, color in zip(PLOT_SPACINGS, line_colors)
            if (REFERENCE_LENGTH, d, cycle_id) in soc_true
        ] + [(cycle["pred"], "black")]
        xy_plot(
            [cycle["t"] / 3600.0] * len(curves),
            [100.0 * soc for soc, _ in curves],
            line_colors=[color for _, color in curves],
            linestyles=["-"] * (len(curves) - 1) + ["--"],
            xlabel="Time [hours]" if k >= 2 else None,
            ylabel="SoC [%]" if k % 2 == 0 else None,
            ax=ax,
        )
    panel_titles(axes)
    figure_legend(
        fig,
        [
            legend_entry(f"{1e3 * d:g}", kind="marker", color=color)
            for d, color in zip(PLOT_SPACINGS, line_colors)
        ],
        title=D_LABEL,
        loc="outside right center",
        ncols=1,
    )
    figure_legend(
        fig,
        [
            legend_entry("Dynamic model"),
            legend_entry("GRU surrogate", linestyle="--"),
        ],
    )
    save_figure(fig, RESULTS_DIR / "soc_trajectories.png")

    print(f"results saved to {RESULTS_DIR}")
