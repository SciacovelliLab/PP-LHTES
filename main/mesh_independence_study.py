"""
Mesh and time-step independence study of the reference pillow-plate store.

Procedure:

1. One numerical setting is varied at a time (`SWEEPS`), the other two stay
   at their reference values: the axial cell length dx, the PCM node
   spacing dy, and the tolerance of the adaptive time step.
2. Every case runs a charge (PCM from 70 °C, HTF at 120 °C) and a discharge
   (PCM from 90 °C, HTF at 40 °C) for `TOTAL_TIME`.
3. The error of a case is its mean |SoC difference| to the finest setting
   of its sweep, in SoC percentage points.

Outputs (results/mesh_independence_study/):
- cases/<mode>_dx<dx>mm_dy<dy>mm_tol<tol>.csv: t [s], SoC [-], T_pcm [K]
  (mean over the whole store), T_htf_in [K], T_htf_out [K] for every case.
- convergence.csv: mode, sweep, value, mean |SoC error| [%], max |SoC
  error| [%], number of stored steps of every case.
- soc_<mode>.csv: SoC of every case on the common comparison grid.
- convergence.png (Fig. 17 of the publication): mean |SoC error| vs dx (a),
  dy (b) and tol (c).
- soc_charge.png (Fig. 18): SoC over time of the charging cases for every
  dx (a), dy (b) and tol (c).

Run from the repository root: python -m main.mesh_independence_study
"""

import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from src.constants import C_TO_K
import src.PhysicsModel as pm
from src.Postprocessing import (
    create_triangle_subplots,
    panel_titles,
    save_figure,
    save_time_series,
    share_ylim,
    shared_legend,
    xy_plot,
)

# =============================================================================
# 1. Input data
# =============================================================================

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results" / "mesh_independence_study"


# Reference numerical settings (as in the parametric studies).
DX_REF = 33.3e-3  # axial cell length [m]
DY_REF = 0.05e-3  # PCM node spacing [m]
TOL_REF = 1e-3  # relative error tolerance of the adaptive time stepping [-]

# Swept settings, coarse -> fine; the last (finest) value is the reference
# solution of its sweep. The realized dx divides L_PP evenly (12 ... 60 cells
# for L_PP = 1 m).
SWEEPS = {
    "dx": [83.3e-3, 50e-3, 33.3e-3, 22.2e-3, 16.7e-3],  # [m]
    "dy": [2e-3, 1e-3, 0.5e-3, 0.25e-3, 0.1e-3, 0.05e-3, 0.025e-3],  # [m]
    "tol": [1e-1, 1e-2, 1e-3, 1e-4],  # [-]
}
# Axis label, display scale and unit of each swept setting.
SWEEP_AXIS = {
    "dx": ("dx [mm]", 1e3, " mm"),
    "dy": ("dy [mm]", 1e3, " mm"),
    "tol": ("adaptive tol [-]", 1.0, ""),
}

# Fixed operating conditions.
MASS_FLOW = 0.3  # [kg/s]
MODES = {
    "charge": {"T_in": 120.0, "T_pcm_0": 70.0},  # [°C]
    "discharge": {"T_in": 40.0, "T_pcm_0": 90.0},
}

# Solver settings.
TOTAL_TIME = 4.0 * 3600  # [s], same window for every case
DT = 30.0  # initial/maximum time step [s]
COMPARE_STEP = 60.0  # common time grid of the SoC comparison [s]
N_WORKERS = 12

# Colours of the two modes in the convergence figure.
MODE_COLORS = {"charge": "#E35D0F", "discharge": "#008CDC"}
MODE_LABELS = {"charge": "charging", "discharge": "discharging"}

# =============================================================================
# 2. System & model definition
# =============================================================================
# Defined at module level so that every worker process builds the same models.

geometry = pm.PillowPlateGeometry(
    pm.PillowPlateGeometryParameters.from_YAML(DATA_DIR / "pillow_plate_geometry.yaml")
)
pcm = pm.PCMParameters.from_YAML(DATA_DIR / "pcm_parameters.yaml")
htf = pm.HTFParameters.from_YAML(DATA_DIR / "htf_parameters.yaml")
wall = pm.WallParameters.from_YAML(DATA_DIR / "wall_parameters.yaml")
physics = pm.EnthalpyFormulation(pcm)


def numerics(sweep, value):
    """Reference (dx, dy, tol) with the swept setting replaced by `value`."""
    settings = {"dx": DX_REF, "dy": DY_REF, "tol": TOL_REF}
    settings[sweep] = value
    return settings["dx"], settings["dy"], settings["tol"]


# =========================================================================
# 3. Running the model
# =========================================================================


def run_case(mode, dx, dy, tol):
    """Simulate one mode with the given numerics; return its time series."""
    mesh = pm.UniformMeshPseudo2D(dx=dx, dy=dy)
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
        tol=tol,
    )
    return {
        "t": result.t,
        "SoC": result.soc,
        "T_pcm": result.T_pcm.mean(axis=(1, 2)),
        "T_htf_in": result.T_htf_in,
        "T_htf_out": result.T_htf_out,
    }


def case_name(mode, dx, dy, tol):
    return f"{mode}_dx{1e3 * dx:.1f}mm_dy{1e3 * dy:.3f}mm_tol{tol:.0e}"


if __name__ == "__main__":
    # Unique cases: the reference settings are shared by all three sweeps.
    cases = sorted(
        {
            (mode, *numerics(sweep, value))
            for mode in MODES
            for sweep, values in SWEEPS.items()
            for value in values
        },
        key=lambda case: (case[2], case[3]),  # finest dy / tol first: slowest
    )
    results = {}  # (mode, dx, dy, tol) -> time series; failed cases are missing

    print(f"running {len(cases)} cases on {N_WORKERS} workers")
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(run_case, *case): case for case in cases}
        for n, future in enumerate(as_completed(futures), start=1):
            case = futures[future]
            mode, dx, dy, tol = case
            label = (
                f"{mode}, dx = {1e3 * dx:.1f} mm, dy = {1e3 * dy:.3f} mm, "
                f"tol = {tol:.0e}"
            )
            try:
                results[case] = future.result()
            except Exception as error:  # keep the sweep going; point stays blank
                print(f"[{n}/{len(cases)}] FAILED: {label}: {error}")
                continue
            print(f"[{n}/{len(cases)}] done: {label}")
            save_time_series(
                RESULTS_DIR / "cases" / f"{case_name(*case)}.csv", **results[case]
            )

    # --- SoC errors against the finest member of each sweep ------------------
    t_grid = np.arange(0.0, TOTAL_TIME + 1e-9, COMPARE_STEP)

    def soc_on_grid(mode, sweep, value):
        """SoC of one case on the comparison grid; None if missing."""
        case = results.get((mode, *numerics(sweep, value)))
        return None if case is None else np.interp(t_grid, case["t"], case["SoC"])

    rows = []  # (mode, sweep, value, mean error [%], max error [%], n_steps)
    errors = {}  # (mode, sweep) -> (values, mean errors [%]), reference excluded
    for mode in MODES:
        soc_columns = {"t": t_grid}
        for sweep, values in SWEEPS.items():
            reference = soc_on_grid(mode, sweep, values[-1])
            plot_values, plot_errors = [], []
            for value in values:
                soc = soc_on_grid(mode, sweep, value)
                if soc is None:
                    continue
                soc_columns[f"SoC_{sweep}_{value:g}"] = soc
                mean_error = max_error = np.nan
                if reference is not None:
                    difference = 100.0 * np.abs(soc - reference)
                    mean_error, max_error = difference.mean(), difference.max()
                    if value != values[-1]:
                        plot_values.append(value)
                        plot_errors.append(mean_error)
                n_steps = len(results[(mode, *numerics(sweep, value))]["t"]) - 1
                rows.append((mode, sweep, value, mean_error, max_error, n_steps))
            errors[(mode, sweep)] = (np.array(plot_values), np.array(plot_errors))
        save_time_series(RESULTS_DIR / f"soc_{mode}.csv", **soc_columns)

    with open(RESULTS_DIR / "convergence.csv", "w", newline="") as f:
        f.write("mode,sweep,value,mean_soc_error [%],max_soc_error [%],n_steps\n")
        for row in rows:
            f.write("{},{},{:g},{:.6g},{:.6g},{}\n".format(*row))

    print("\nmean |SoC error| against the finest member of each sweep [%]:")
    for mode, sweep, value, mean_error, max_error, n_steps in rows:
        print(f"  {mode:<9} {sweep:<3} = {value:<8g} {mean_error:10.4g}")

    # =========================================================================
    # 4. Plotting results
    # =========================================================================

    # --- Mean |SoC error| vs each swept setting (log-log) --------------------
    fig, axes = create_triangle_subplots()
    for ax, sweep in zip(axes, SWEEPS):
        xlabel, scale, _ = SWEEP_AXIS[sweep]
        values = [scale * errors[(mode, sweep)][0] for mode in MODES]
        xy_plot(
            values,
            [errors[(mode, sweep)][1] for mode in MODES],
            labels=[MODE_LABELS[mode] for mode in MODES],
            line_colors=[MODE_COLORS[mode] for mode in MODES],
            markers=["o", "s"],
            xlabel=xlabel,
            ylabel="Mean |SoC error| [%]" if sweep != "dy" else None,
            xscale="log",
            yscale="log",
            xticks=np.unique(np.concatenate(values)),  # the tested values
            ax=ax,
        )
    panel_titles(axes)
    share_ylim(axes)  # the three panels compare directly
    shared_legend(fig, axes, ncols=len(MODES))
    save_figure(fig, RESULTS_DIR / "convergence.png")

    # --- SoC over time of the charging cases ----------------------------------
    # Discharging is symmetric (equal solid/liquid properties), so it is only
    # reported in convergence.png and soc_discharge.csv.
    fig, axes = create_triangle_subplots()
    for ax, sweep in zip(axes, SWEEPS):
        _, scale, unit = SWEEP_AXIS[sweep]
        values = [
            value
            for value in SWEEPS[sweep]
            if ("charge", *numerics(sweep, value)) in results
        ]
        series = [results[("charge", *numerics(sweep, value))] for value in values]
        xy_plot(
            [case["t"] / 3600.0 for case in series],
            [case["SoC"] for case in series],
            labels=[f"{sweep} = {scale * value:.3g}{unit}" for value in values],
            legend_kwargs={"loc": "lower right", "fontsize": "small"},
            xlabel="Time [h]",
            ylabel="SoC [-]" if sweep != "dy" else None,
            ax=ax,
        )
    panel_titles(axes)
    save_figure(fig, RESULTS_DIR / "soc_charge.png")

    print(f"results saved to {RESULTS_DIR}")
