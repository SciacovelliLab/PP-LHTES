"""
Geometry-parameters study: charging and discharging time of the pillow-plate
store versus the plate length L_PP, plate height H_PP and PCM layer thickness
delta_PCM, at a fixed storage capacity.

Procedure:

1. For every (H_PP, L_PP, delta_PCM) of the grid, the number of PCM layers
   N_PCM is chosen to meet `CAPACITY_TARGET` (between 70 and 120 °C).
   Geometries more than `CAPACITY_TOL` off the target are skipped.
2. Every remaining geometry is charged (PCM from 70 °C) and discharged (PCM
   from 90 °C) at the inlet conditions of `MODES` and `MASS_FLOW`.
   Charging time = first time SoC >= 0.9; discharging time = first time
   SoC <= 0.1.
3. The times are averaged over H_PP (small effect) and plotted as contours
   over (delta_PCM, L_PP).
4. SoC over time is plotted for a few thicknesses at the reference L_PP and
   H_PP.

Storage capacity: Q = V_pcm * (rho_s * Lh + rho_s * cp_s * (T_m - T_COLD)
+ rho_l * cp_l * (T_HOT - T_m)), with V_pcm the PCM volume.

Outputs (results/geometry_parameters_study/):
- feasible_geometries.csv: H, L, delta, N_PCM, capacity, charging and
  discharging time of every feasible geometry.
- cases/<mode>_H<H>_L<L>_d<delta>.csv: t [s], SoC [-], T_pcm [K] (mean over
  the whole store), T_htf_in [K], T_htf_out [K] for every case.
- charging_time.csv, discharging_time.csv: the H-averaged time maps [hours].
- charge_discharge_time.png (Fig. 9 of the publication): the two contour
  plots side by side.
- soc_vs_spacing.png (Fig. 8): SoC over time for several spacings (charge,
  discharge).

Run from the repository root: python -m main.geometry_parameters_study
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
    contour_plot,
    create_subplots,
    panel_titles,
    save_figure,
    save_sweep_result,
    save_time_series,
    scatter_plot,
    shared_legend,
    time_to_threshold,
    xy_plot,
)

# =============================================================================
# 1. Input data
# =============================================================================

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results" / "geometry_parameters_study"

J_TO_KWH = 1.0 / 3.6e6

# Swept geometry parameters.
# Plain Python floats so that grid points compare equal to the reference values
# below (results are keyed by (mode, H, L, delta)).
HEIGHTS = [0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.5, 3.0]  # H_PP [m]
LENGTHS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]  # L_PP [m]
SPACINGS = [
    5e-3,
    8e-3,
    12e-3,
    16e-3,
    20e-3,
    25e-3,
    30e-3,
    40e-3,
    50e-3,
]  # delta_PCM [m]

# Capacity screening.
CAPACITY_TARGET = 25.0  # [kWh]
CAPACITY_TOL = 0.10  # relative, +-10 %
N_LAYERS_MIN, N_LAYERS_MAX = 2, 50
T_COLD, T_HOT = 70.0 + C_TO_K, 120.0 + C_TO_K  # capacity temperature window [K]

# Fixed operating conditions for all geometries.
MASS_FLOW = 0.3  # [kg/s]
MODES = {
    "charge": {
        "T_in": 120.0,  # HTF inlet temperature [°C]
        "T_pcm_0": 70.0,  # initial PCM temperature [°C]
        "soc_threshold": 0.9,  # charging time = first time SoC >= 0.9
        "soc_stop": 1.0,  # stop the simulation once fully charged
    },
    "discharge": {
        "T_in": 40.0,
        "T_pcm_0": 90.0,
        "soc_threshold": 0.1,
        "soc_stop": 0.0,
    },
}

# Solver settings.
TOTAL_TIME = 12.0 * 3600  # [s], upper bound: each case stops once fully (dis)charged
SOC_STOP_TOL = 1e-3  # SoC only approaches 0 / 1 asymptotically
DT = 30.0  # initial/maximum time step [s]
TOL = 1e-3  # relative error tolerance of the adaptive time stepping [-]
DX = 33.3e-3  # axial cell length [m]
DY = 0.05e-3  # PCM node spacing [m]
N_WORKERS = 12

# Reference geometry
REFERENCE_SPACING = 40e-3  # [m]
REFERENCE_LENGTH = 1.0  # [m]
REFERENCE_HEIGHT = 0.8  # [m]

# Time-series figure: SoC vs time for several spacings at the reference L_PP and
# H_PP. These geometries are run in addition to the sweep (N_PCM again chosen
# to meet the capacity target); they do not enter the time maps.
SOC_SPACINGS = [10e-3, 20e-3, 30e-3, 40e-3, 50e-3]  # [m]
SOC_TIME_MAX = 6.0  # time axis limit [hours]
TIME_CONTOURS = [0.5, 1.0, 2.0, 3.0]  # labelled lines of the time maps [hours]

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


def make_geometry(height, length, spacing, n_layers):
    """Pillow-plate geometry with the base parameters and the given sizes."""
    params = dataclasses.replace(
        base_geometry_params,
        height=float(height),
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


def select_layers(height, length, spacing):
    """N_PCM that meets the capacity target, or None if it is infeasible.

    Q is affine in N_PCM (pcm_cross_section is N * H * delta plus stack
    additions that are linear in N), so Q at two N values gives the continuous
    solution of Q(N) = CAPACITY_TARGET exactly; it is rounded to the nearest
    integer.

    Returns:
        tuple[int, float] or None: (N_PCM, capacity [kWh]).
    """
    q_min = storage_capacity(make_geometry(height, length, spacing, N_LAYERS_MIN))
    q_next = storage_capacity(
        make_geometry(height, length, spacing, N_LAYERS_MIN + 1)
    )
    n_continuous = N_LAYERS_MIN + (CAPACITY_TARGET - q_min) / (q_next - q_min)
    n_layers = int(round(n_continuous))
    if not N_LAYERS_MIN <= n_layers <= N_LAYERS_MAX:
        return None
    capacity = storage_capacity(make_geometry(height, length, spacing, n_layers))
    if abs(capacity - CAPACITY_TARGET) / CAPACITY_TARGET > CAPACITY_TOL:
        return None
    return n_layers, capacity


# =========================================================================
# 3. Running the model
# =========================================================================


def run_case(mode, height, length, spacing, n_layers):
    """Simulate one geometry in one mode; return its time series as a dict."""
    geometry = make_geometry(height, length, spacing, n_layers)
    mesh = pm.UniformMeshPseudo2D(dx=DX, dy=DY)
    model = pm.LHTESModel(geometry, physics, htf, wall, mesh, dt=DT)

    T_pcm_0 = MODES[mode]["T_pcm_0"] + C_TO_K
    T_htf_in = MODES[mode]["T_in"] + C_TO_K
    T_cold, T_hot = (T_pcm_0, T_htf_in) if mode == "charge" else (T_htf_in, T_pcm_0)

    result = model.solve(
        T_pcm_0=T_pcm_0,
        total_time=TOTAL_TIME,
        operating_conditions=pm.SystemOperatingConditions(
            mass_flow=MASS_FLOW, T_htf_in=T_htf_in, T_cold=T_cold, T_hot=T_hot
        ),
        adaptive_time_step=True,
        tol=TOL,
        stop_soc=MODES[mode]["soc_stop"],
        stop_soc_tol=SOC_STOP_TOL,
    )
    return {
        "t": result.t,
        "SoC": result.soc,
        "T_pcm": result.T_pcm.mean(axis=(1, 2)),
        "T_htf_in": result.T_htf_in,
        "T_htf_out": result.T_htf_out,
    }


def case_name(mode, height, length, spacing):
    return f"{mode}_H{height:.3f}_L{length:.2f}_d{1e3 * spacing:.2f}mm"


if __name__ == "__main__":
    # --- Capacity screening ---------------------------------------------------
    geometries = {}  # (H, L, delta) -> (N_PCM, capacity [kWh]); feasible only
    for height in HEIGHTS:
        for length in LENGTHS:
            for spacing in SPACINGS:
                selection = select_layers(height, length, spacing)
                if selection is not None:
                    geometries[(height, length, spacing)] = selection
    n_grid = len(HEIGHTS) * len(LENGTHS) * len(SPACINGS)
    print(f"{len(geometries)} of {n_grid} geometries are feasible\n")

    # Geometries of the SoC-vs-spacing figure (reference H_PP and L_PP).
    soc_geometries = {}
    for spacing in SOC_SPACINGS:
        selection = select_layers(REFERENCE_HEIGHT, REFERENCE_LENGTH, spacing)
        if selection is not None:
            soc_geometries[(REFERENCE_HEIGHT, REFERENCE_LENGTH, spacing)] = selection
        else:
            print(f"SoC figure: delta = {1e3 * spacing:.0f} mm misses the capacity target")

    # Build the list of cases to run: (mode, H, L, delta, N_PCM) for every
    # feasible geometry of the sweep and of the SoC figure.
    cases = [
        (mode, height, length, spacing, n_layers)
        for mode in MODES
        for (height, length, spacing), (n_layers, _) in {
            **geometries,
            **soc_geometries,
        }.items()
    ]
    # Thick plates are the slowest: start them first.
    cases.sort(key=lambda case: -case[3])
    results = {}  # (mode, H, L, delta) -> time series; failed cases are missing

    print(f"running {len(cases)} cases on {N_WORKERS} workers")
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(run_case, *case): case for case in cases}
        for n, future in enumerate(as_completed(futures), start=1):
            mode, height, length, spacing, n_layers = futures[future]
            key = (mode, height, length, spacing)
            label = (
                f"{mode}, H = {height:.3f} m, L = {length:.2f} m, "
                f"delta = {1e3 * spacing:.2f} mm, N = {n_layers}"
            )
            try:
                results[key] = future.result()
            except Exception as error:  # keep the sweep going; cell stays blank
                print(f"[{n}/{len(cases)}] FAILED: {label}: {error}")
                continue
            print(f"[{n}/{len(cases)}] done: {label}")
            save_time_series(
                RESULTS_DIR / "cases" / f"{case_name(*key)}.csv", **results[key]
            )

    def cycle_time(mode, height, length, spacing):
        """Charging/discharging time [hours]; nan if missing or not reached."""
        case = results.get((mode, height, length, spacing))
        if case is None:
            return np.nan
        threshold = MODES[mode]["soc_threshold"]
        return time_to_threshold(case["t"], case["SoC"], threshold) / 3600.0

    # =========================================================================
    # 4. Table of feasible geometries and time maps (averaged over H_PP)
    # =========================================================================

    spacings_mm = 1e3 * np.asarray(SPACINGS)
    maps = {}  # mode -> time [h] of shape (L, delta)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "feasible_geometries.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "H_PP [m]",
                "L_PP [m]",
                "delta_PCM [mm]",
                "N_PCM [-]",
                "capacity [kWh]",
                "charging_time [h]",
                "discharging_time [h]",
            ]
        )
        for (height, length, spacing), (n_layers, capacity) in geometries.items():
            writer.writerow(
                [
                    f"{height:.4f}",
                    f"{length:.4f}",
                    f"{1e3 * spacing:.4f}",
                    n_layers,
                    f"{capacity:.4f}",
                    f"{cycle_time('charge', height, length, spacing):.6g}",
                    f"{cycle_time('discharge', height, length, spacing):.6g}",
                ]
            )

    for mode, name in [("charge", "charging_time"), ("discharge", "discharging_time")]:
        times = np.full((len(HEIGHTS), len(LENGTHS), len(SPACINGS)), np.nan)
        for h, height in enumerate(HEIGHTS):
            for j, length in enumerate(LENGTHS):
                for i, spacing in enumerate(SPACINGS):
                    times[h, j, i] = cycle_time(mode, height, length, spacing)
        with warnings.catch_warnings():  # all-nan (infeasible) cells stay nan
            warnings.simplefilter("ignore", category=RuntimeWarning)
            maps[mode] = np.nanmean(times, axis=0)  # (L, delta)
        save_sweep_result(
            spacings_mm,
            LENGTHS,
            maps[mode],
            RESULTS_DIR / f"{name}.csv",
            x_name="delta_PCM [mm]",
            y_name="L_PP [m]",
            z_name=f"{name} (mean over H_PP) [h]",
        )

    # =========================================================================
    # 5. Plotting results
    # =========================================================================

    # --- Charging / discharging time contours (averaged over H_PP) -----------
    fig, axes = create_subplots(1, 2, sharey=True)
    for ax, mode in zip(axes, MODES):
        contour_plot(
            spacings_mm,
            LENGTHS,
            maps[mode],
            xlabel=r"$\delta_{pcm}$ [mm]",
            ylabel=r"$L_{pp}$ [m]" if mode == "charge" else None,
            colorbar_label=f"{'Charging' if mode == 'charge' else 'Discharging'} time [hours]",
            line_levels=TIME_CONTOURS,
            line_label_format="{:g} h",
            ax=ax,
        )
        grid_x, grid_y = np.meshgrid(spacings_mm, LENGTHS)
        scatter_plot(  # simulated (delta_PCM, L_PP) points
            grid_x.ravel(),
            grid_y.ravel(),
            markersize=2.5,
            facecolor="grey",
            edgecolor="grey",
            ax=ax,
        )
        scatter_plot(
            1e3 * REFERENCE_SPACING,
            REFERENCE_LENGTH,
            marker="*",
            markersize=14,
            label="Chosen configuration",
            ax=ax,
        )
    panel_titles(axes)
    shared_legend(fig, axes)
    save_figure(fig, RESULTS_DIR / "charge_discharge_time.png")

    # --- SoC over time for several spacings (reference L_PP, H_PP) -----------
    fig, axes = create_subplots(1, 2, sharey=True)
    for ax, mode in zip(axes, MODES):
        spacings = [
            spacing
            for spacing in SOC_SPACINGS
            if (mode, REFERENCE_HEIGHT, REFERENCE_LENGTH, spacing) in results
        ]
        series = [
            results[(mode, REFERENCE_HEIGHT, REFERENCE_LENGTH, spacing)]
            for spacing in spacings
        ]
        xy_plot(
            [case["t"] / 3600.0 for case in series],
            [100.0 * case["SoC"] for case in series],
            labels=[f"{1e3 * spacing:.0f} mm" for spacing in spacings],
            xlabel="Time [hours]",
            ylabel="SoC [%]" if mode == "charge" else None,
            xlim=(0.0, SOC_TIME_MAX),
            ax=ax,
        )
    panel_titles(axes)
    shared_legend(fig, axes, ncols=len(SOC_SPACINGS), title=r"$\delta_{pcm}$")
    save_figure(fig, RESULTS_DIR / "soc_vs_spacing.png")

    print(f"results saved to {RESULTS_DIR}")
