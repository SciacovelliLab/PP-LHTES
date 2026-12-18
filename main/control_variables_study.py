"""
Control-variables study: charging and discharging time of the pillow-plate
store versus the HTF inlet temperature and mass flow rate.

Procedure:

1. Every (T_htf_in, m_htf) pair is simulated with constant inlet conditions:
   - charge:    PCM starts at 70 °C (SoC from 70 °C to T_htf_in),
   - discharge: PCM starts at 90 °C (SoC from T_htf_in to 90 °C).
2. Charging time = first time SoC >= 0.9; discharging time = first time
   SoC <= 0.1. A case stops once fully (dis)charged or at `TOTAL_TIME`;
   failed cases are left blank (grey in the heatmap).

Outputs (results/control_variables_study/):
- cases/<mode>_Tin<T>C_m<m>.csv: t [s], SoC [-], T_pcm [K] (mean over the
  whole store), T_htf_in [K], T_htf_out [K] for every case.
- charging_time.csv, discharging_time.csv: the two time maps [hours].
- charge_discharge_time.png (Fig. 10 of the publication): the two heatmaps
  side by side.
- time_series/time_series_m<m>.png: PCM temperature and SoC over time for a
  few inlet temperatures, one figure per mass flow in `TIME_SERIES_MASS_FLOWS`
  (Fig. 7: time_series_m0.30.png).

Run from the repository root: python -m main.control_variables_study
"""

import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from src.constants import C_TO_K
import src.PhysicsModel as pm
from src.Postprocessing import (
    create_subplots,
    heatmap_plot,
    panel_titles,
    save_figure,
    save_sweep_result,
    save_time_series,
    time_to_threshold,
    xy_plot,
)

# =============================================================================
# 1. Input data
# =============================================================================

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results" / "control_variables_study"


# Swept control variables.
MASS_FLOWS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]  # [kg/s]
MODES = {
    "charge": {
        "T_in": [90.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0],  # [°C]
        "T_pcm_0": 70.0,  # initial PCM temperature [°C]
        "soc_threshold": 0.9,  # charging time = first time SoC >= 0.9
        "soc_stop": 1.0,  # stop the simulation once fully charged
    },
    "discharge": {
        "T_in": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],  # [°C]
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
DX = 33.3e-3  # axial cell length [m]; < ~0.05 m keeps the HTF march stable at 0.1 kg/s
DY = 0.05e-3  # PCM node spacing [m]
N_WORKERS = 12

# Time-series figures: a few inlet temperatures [°C], one figure per mass flow.
TIME_SERIES_MASS_FLOWS = MASS_FLOWS  # [kg/s], each must be one of MASS_FLOWS
TIME_SERIES_T_IN = {
    "charge": [90.0, 110.0, 130.0, 150.0],
    "discharge": [10.0, 30.0, 50.0, 70.0],
}
TIME_SERIES_T_MAX = 10.0  # time axis limit [hours]

# =============================================================================
# 2. System & model definition
# =============================================================================
# Defined at module level so that every worker process builds the same model.

geometry = pm.PillowPlateGeometry(
    pm.PillowPlateGeometryParameters.from_YAML(DATA_DIR / "pillow_plate_geometry.yaml")
)
pcm = pm.PCMParameters.from_YAML(DATA_DIR / "pcm_parameters.yaml")
htf = pm.HTFParameters.from_YAML(DATA_DIR / "htf_parameters.yaml")
wall = pm.WallParameters.from_YAML(DATA_DIR / "wall_parameters.yaml")
physics = pm.EnthalpyFormulation(pcm)
mesh = pm.UniformMeshPseudo2D(dx=DX, dy=DY)
model = pm.LHTESModel(geometry, physics, htf, wall, mesh, dt=DT)

# =========================================================================
# 3. Running the model
# =========================================================================


def case_path(mode, T_in, mass_flow):
    return RESULTS_DIR / "cases" / f"{mode}_Tin{T_in:.0f}C_m{mass_flow:.2f}.csv"


def run_case(mode, T_in, mass_flow):
    """Simulate one case; return its time series as a dict of arrays."""
    T_pcm_0 = MODES[mode]["T_pcm_0"] + C_TO_K
    T_htf_in = T_in + C_TO_K
    T_cold, T_hot = (T_pcm_0, T_htf_in) if mode == "charge" else (T_htf_in, T_pcm_0)

    result = model.solve(
        T_pcm_0=T_pcm_0,
        total_time=TOTAL_TIME,
        operating_conditions=pm.SystemOperatingConditions(
            mass_flow=mass_flow, T_htf_in=T_htf_in, T_cold=T_cold, T_hot=T_hot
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


if __name__ == "__main__":
    print(f"PCM melting temperature: {pcm.Tm - C_TO_K:.1f} °C")
    print(f"mesh: {mesh.Nx} axial cells x {mesh.Ny} PCM nodes\n")

    cases = [
        (mode, T_in, mass_flow)
        for mode in MODES
        for mass_flow in MASS_FLOWS  # low flows first: they are the slowest
        for T_in in MODES[mode]["T_in"]
    ]
    results = {}  # (mode, T_in, mass_flow) -> time series; failed cases are missing

    print(f"running {len(cases)} cases on {N_WORKERS} workers")
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(run_case, *case): case for case in cases}
        for n, future in enumerate(as_completed(futures), start=1):
            mode, T_in, mass_flow = case = futures[future]
            label = f"{mode}, T_in = {T_in:.0f} °C, m = {mass_flow:.2f} kg/s"
            try:
                results[case] = future.result()
            except Exception as error:  # keep the sweep going; cell stays blank
                print(f"[{n}/{len(cases)}] FAILED: {label}: {error}")
                continue
            print(f"[{n}/{len(cases)}] done: {label}")
            save_time_series(case_path(*case), **results[case])

    # =========================================================================
    # 4. Charging / discharging times
    # =========================================================================

    maps = {}  # mode -> (T_in [°C], time [h] of shape (mass flows, T_in))
    for mode, name in [("charge", "charging_time"), ("discharge", "discharging_time")]:
        T_ins = MODES[mode]["T_in"]
        times = np.full((len(MASS_FLOWS), len(T_ins)), np.nan)  # [hours]
        for j, mass_flow in enumerate(MASS_FLOWS):
            for i, T_in in enumerate(T_ins):
                case = results.get((mode, T_in, mass_flow))
                if case is not None:
                    times[j, i] = (
                        time_to_threshold(
                            case["t"], case["SoC"], MODES[mode]["soc_threshold"]
                        )
                        / 3600.0
                    )
        maps[mode] = (T_ins, times)
        save_sweep_result(
            T_ins,
            MASS_FLOWS,
            times,
            RESULTS_DIR / f"{name}.csv",
            x_name="T_htf_in [C]",
            y_name="m_htf [kg/s]",
            z_name=f"{name} [h]",
        )

    # =========================================================================
    # 5. Plotting results
    # =========================================================================

    # --- Charging / discharging time heatmaps --------------------------------
    fig, axes = create_subplots(1, 2, sharey=True)
    for ax, mode in zip(axes, MODES):
        T_ins, times = maps[mode]
        heatmap_plot(
            T_ins,
            MASS_FLOWS,
            times,
            xlabel=r"$T_{htf,in}$ [°C]",
            ylabel=r"$\dot{m}_{htf}$ [kg/s]" if mode == "charge" else None,
            colorbar_label=f"{'Charging' if mode == 'charge' else 'Discharging'} time [hours]",
            categorical=True,
            ax=ax,
        )
    panel_titles(axes)
    save_figure(fig, RESULTS_DIR / "charge_discharge_time.png")

    # --- PCM temperature (top) and SoC (bottom) over time, per mass flow -----
    for mass_flow in TIME_SERIES_MASS_FLOWS:
        fig, axes = create_subplots(2, 2, sharex=True)
        for col, mode in enumerate(MODES):
            T_ins = [
                T_in
                for T_in in TIME_SERIES_T_IN[mode]
                if (mode, T_in, mass_flow) in results
            ]
            series = [results[(mode, T_in, mass_flow)] for T_in in T_ins]
            t_hours = [case["t"] / 3600.0 for case in series]
            xlim = (0.0, TIME_SERIES_T_MAX)
            xy_plot(
                t_hours,
                [case["T_pcm"] - C_TO_K for case in series],
                ylabel=r"$T_{pcm}$ [°C]" if col == 0 else None,
                xlim=xlim,
                ax=axes[0, col],
            )
            xy_plot(
                t_hours,
                [100.0 * case["SoC"] for case in series],
                labels=[f"{T_in:.0f} °C" for T_in in T_ins],
                legend_below=True,
                legend_ncols=2,  # no wider than the panel, or the layout narrows the column
                legend_title=r"$T_{htf,in}$",
                legend_offset=0.18,
                xlabel="Time [hours]",
                ylabel="SoC [%]" if col == 0 else None,
                xlim=xlim,
                ax=axes[1, col],
            )
        panel_titles(axes)  # (a) (b) on top, (c) (d) below
        save_figure(
            fig,
            RESULTS_DIR / "time_series" / f"time_series_m{mass_flow:.2f}.png",
            close=True,
        )

    print(f"results saved to {RESULTS_DIR}")
