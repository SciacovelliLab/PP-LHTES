"""
Surrogate training data: simulate the pillow-plate store over random HTF
inlet cycles, to train, validate and test the GRU surrogate.

Procedure:

1. Generate random cycles: T_htf_in(t), m_dot(t) and an initial PCM state.
   In-distribution: step, non-uniform step and sensitive-region step cycles;
   out-of-distribution: ramp and sine cycles. Split: train / val / test_id /
   test_ood = 40 / 10 / 10 / 8 cycles.
2. Simulate every cycle with the physics-based model.
3. Interpolate the results onto the input time grid.

`SAMPLING` sets where the 20 id_sensitive training cycles (and 2 each in
val and test_id) lie:

- "uniform":   the whole operating envelope (the published estimator),
- "sensitive": 40-120 °C and 0.2-0.6 kg/s.

Run once per setting; each writes to its own folder.

Outputs (results/surrogate_data/<no|with>_sensitive_ranges/, for the
uniform / sensitive strategy):
- config.json: generator settings.
- cycle_metadata.csv: one row per cycle (type, split, initial state, input
  statistics).
- <split>/<cycle_id>.csv: one file per simulated cycle, on the uniform input
  grid, with columns cycle_id, cycle_type, split, T_pcm_0 [°C],
  melt_fraction_0 [-] (repeated on every row), t [s], T_htf_in [°C],
  m_dot [kg/s], T_htf_out [°C], T_pcm [°C] and melt_fraction [-] (means
  over the whole store), H_pcm [J/m^3] (mean PCM enthalpy), SoC [-]
  (between `T_COLD` and `T_HOT`). Read by `src.Surrogate.data_handling`.
- failed_cycles.txt: cycles whose simulation failed (if any).
- input_families.png (Fig. 6, left, of the publication): HTF inlet
  temperature and mass flow of the first cycle of each family in
  `EXAMPLE_FAMILIES`.

Finished cycles are skipped, so an interrupted run can be restarted. Delete
the results folder to regenerate everything.

Run from the repository root: python -m main.training_data_generation
"""

import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from src.constants import C_TO_K
import src.PhysicsModel as pm
from src.Postprocessing import (
    create_subplots,
    figure_legend,
    legend_entry,
    panel_titles,
    save_cycle_data,
    save_cycles,
    save_figure,
    twin_axis,
    xy_plot,
)
from src.Surrogate import InputGenerationConfig, generate_cycles

# =============================================================================
# 1. Input data
# =============================================================================

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


# Input generation.
SEED = 42
DURATION_H = 10.0  # cycle duration [h]
SAMPLE_DT = 10.0  # sampling interval of inputs and outputs [s]
T_HTF_RANGE = (10.0, 150.0)  # operating envelope of T_htf_in [°C]
M_DOT_RANGE = (0.2, 2.0)  # operating envelope of m_dot [kg/s]
T_PCM_0_RANGE = (20.0, 130.0)  # range of the initial PCM temperature [°C]

# Sampling strategy: "uniform" or "sensitive" (see the module docstring).
SAMPLING = "uniform"
SAMPLING_REGION = {  # band of the id_sensitive cycles: (T_htf_in [°C], m_dot [kg/s])
    "sensitive": ((40.0, 120.0), (0.2, 0.6)),  # high-sensitivity region (Section 5.3)
    "uniform": (T_HTF_RANGE, M_DOT_RANGE),  # full operating envelope
}
RESULTS_DIR = ROOT_DIR / "results" / "surrogate_data" / {
    "uniform": "no_sensitive_ranges",
    "sensitive": "with_sensitive_ranges",
}[SAMPLING]

# Number of cycles per split and cycle type.
N_CYCLES = {
    "train": {"id_step": 12, "id_non_uniform_step": 8, "id_sensitive": 20},
    "val": {"id_step": 5, "id_non_uniform_step": 3, "id_sensitive": 2},
    "test_id": {"id_step": 5, "id_non_uniform_step": 3, "id_sensitive": 2},
    "test_ood": {"ood_sine": 4, "ood_ramp": 4},
}

# SoC reference temperatures: the operating envelope.
T_COLD, T_HOT = T_HTF_RANGE[0] + C_TO_K, T_HTF_RANGE[1] + C_TO_K  # [K]

# Solver settings (as in the parametric studies).
DT = 30.0  # initial/maximum time step [s]
TOL = 1e-3  # relative error tolerance of the adaptive time stepping [-]
DX = 33.3e-3  # axial cell length [m]; < ~0.05 m keeps the HTF march stable at 0.1 kg/s
DY = 0.05e-3  # PCM node spacing [m]
N_WORKERS = 12

# Figure: one example cycle per input family, panels (a)-(d).
EXAMPLE_FAMILIES = ["id_step", "id_non_uniform_step", "ood_sine", "ood_ramp"]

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

generation_config = InputGenerationConfig(
    dt=SAMPLE_DT,
    duration_h=DURATION_H,
    T_htf_min=T_HTF_RANGE[0],
    T_htf_max=T_HTF_RANGE[1],
    m_dot_min=M_DOT_RANGE[0],
    m_dot_max=M_DOT_RANGE[1],
    T_pcm0_min=T_PCM_0_RANGE[0],
    T_pcm0_max=T_PCM_0_RANGE[1],
    T_m=pcm.Tm - C_TO_K,
    sensitive_T_range=SAMPLING_REGION[SAMPLING][0],
    sensitive_m_dot_range=SAMPLING_REGION[SAMPLING][1],
    n_cycles=N_CYCLES,
    seed=SEED,
)

# =============================================================================
# 3. Running the model
# =============================================================================


def cycle_path(cycle):
    return RESULTS_DIR / cycle.split / f"{cycle.cycle_id}.csv"


def run_cycle(cycle):
    """Simulate one cycle; return its outputs on the uniform input time grid."""
    result = model.solve(
        T_pcm_0=cycle.T_pcm_0 + C_TO_K,
        melt_fraction_0=cycle.melt_fraction_0,
        total_time=cycle.t[-1],
        operating_conditions=pm.SystemOperatingConditions(
            mass_flow=(cycle.m_dot, cycle.t),
            T_htf_in=(cycle.T_htf_in + C_TO_K, cycle.t),
            T_cold=T_COLD,
            T_hot=T_HOT,
        ),
        adaptive_time_step=True,
        tol=TOL,
    )
    outputs = {
        "T_htf_out": result.T_htf_out - C_TO_K,
        "T_pcm": result.T_pcm.mean(axis=(1, 2)) - C_TO_K,
        "melt_fraction": result.melt_fraction.mean(axis=(1, 2)),
        "H_pcm": result.H_pcm.mean(axis=(1, 2)),
        "SoC": result.soc,
    }
    return {name: np.interp(cycle.t, result.t, values) for name, values in outputs.items()}


def load_result(cycle):
    """Read the numeric columns of a finished cycle back from its CSV."""
    data = np.genfromtxt(
        cycle_path(cycle), delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    return {
        name: data[name].astype(float)
        for name in data.dtype.names
        if data.dtype[name].kind != "U"
    }


# =============================================================================
# 4. Plotting results
# =============================================================================

T_IN_COLOR, M_DOT_COLOR = "blue", "red"


def plot_input_families(examples, path):
    """HTF inlet temperature (left axis) and mass flow (right axis) of one
    cycle per family, panels (a)-(d) in the order of `examples`.

    Args:
        examples (list[dict]): Numeric columns of a cycle CSV (t [s],
            T_htf_in [°C], m_dot [kg/s]), one per panel.
        path (pathlib.Path): Output file.
    """
    fig, axes = create_subplots(2, 2, sharex=True, panel_height=0.75)
    for k, (ax, case) in enumerate(zip(axes.flat, examples)):
        t_hours = case["t"] / 3600.0
        twin = twin_axis(ax, left_color=T_IN_COLOR, right_color=M_DOT_COLOR)
        xy_plot(
            [t_hours],
            [case["T_htf_in"]],
            line_colors=[T_IN_COLOR],
            xlabel="Time [hours]" if k >= 2 else None,
            ylabel=r"$T_{htf,in}$ [°C]" if k % 2 == 0 else None,
            ax=ax,
        )
        xy_plot(
            [t_hours],
            [case["m_dot"]],
            line_colors=[M_DOT_COLOR],
            linestyles=["--"],
            ylabel=r"$\dot{m}_{htf}$ [kg/s]",
            grid=False,
            ax=twin,
        )
    panel_titles(axes)
    figure_legend(
        fig,
        [
            legend_entry(r"$T_{htf,in}$", color=T_IN_COLOR),
            legend_entry(r"$\dot{m}_{htf}$", color=M_DOT_COLOR, linestyle="--"),
        ],
    )
    save_figure(fig, path)


if __name__ == "__main__":
    print(f"PCM melting temperature: {pcm.Tm - C_TO_K:.1f} °C")
    print(f"mesh: {mesh.Nx} axial cells x {mesh.Ny} PCM nodes\n")

    cycles = generate_cycles(generation_config)
    save_cycles(cycles, generation_config, RESULTS_DIR, write_inputs=False)
    print(
        f"generated {len(cycles)} cycles ({SAMPLING} sampling), "
        f"settings saved to {RESULTS_DIR}"
    )

    todo = [cycle for cycle in cycles if not cycle_path(cycle).exists()]
    print(f"{len(cycles) - len(todo)} cycles already done, running {len(todo)}")

    failed = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(run_cycle, cycle): cycle for cycle in todo}
        for n, future in enumerate(as_completed(futures), start=1):
            cycle = futures[future]
            label = f"{cycle.cycle_id} ({cycle.split}, {cycle.cycle_type})"
            try:
                result = future.result()
            except Exception as error:  # keep going; the cycle is listed as failed
                print(f"[{n}/{len(todo)}] FAILED: {label}: {error}")
                failed.append(f"{label}: {error}")
                continue
            save_cycle_data(cycle_path(cycle), cycle, result)
            print(f"[{n}/{len(todo)}] done: {label}")

    if failed:
        (RESULTS_DIR / "failed_cycles.txt").write_text("\n".join(failed) + "\n")
        print(f"{len(failed)} cycles failed, see {RESULTS_DIR / 'failed_cycles.txt'}")

    # --- Figure: first finished cycle of each family in EXAMPLE_FAMILIES -----
    examples = {}
    for cycle in cycles:
        if (
            cycle.cycle_type in EXAMPLE_FAMILIES
            and cycle.cycle_type not in examples
            and cycle_path(cycle).exists()
        ):
            examples[cycle.cycle_type] = load_result(cycle)
    if len(examples) == len(EXAMPLE_FAMILIES):
        plot_input_families(
            [examples[family] for family in EXAMPLE_FAMILIES],
            RESULTS_DIR / "input_families.png",
        )

    print(f"results saved to {RESULTS_DIR}")
