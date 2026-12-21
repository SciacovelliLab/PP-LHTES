"""
Validation against Roman et al. (2024): charge and discharge of a flat-plate
air/PCM store.

Procedure:

1. Drive the model with the measured HTF inlet temperature.
2. Compare the predicted HTF outlet temperature and PCM temperature (5 mm
   deep) with the numerical reference and the measurements.

Test stand: ten PCM slabs (0.5 m x 0.3 m, 10 mm of PCM) separated by 1 cm
air gaps. Each slab is heated from both sides, so the thermocouples at 5 mm
sit on the symmetry plane of the model.

Outputs (results/validation/):
- <segment>.csv (charge, discharge): t [s], T_htf_out [K], T_pcm [K] (mid-plane,
  mean over the axial cells) of the simulation.
- metrics.csv: per segment and quantity, the MAE and max. error [°C] against
  the numerical reference and the MAE [°C] against the measured points, each
  at the reference's own sample times.
- roman_2024.png (Fig. 4 of the publication): simulated vs numerical
  reference temperatures and the min-max envelope of the measurements, for
  both segments.

Run from the repository root: python -m main.validation
"""

import csv
import pathlib

import numpy as np

from src.constants import C_TO_K
import src.PhysicsModel as pm
from src.Postprocessing import (
    band_plot,
    create_subplots,
    figure_legend,
    legend_entry,
    panel_titles,
    save_figure,
    save_time_series,
    xy_plot,
)

# =============================================================================
# 1. Input data
# =============================================================================

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
CASE_DIR = ROOT_DIR / "data" / "validation"
INPUT_DIR = CASE_DIR / "input"
OUTPUT_DIR = CASE_DIR / "output"
FIGS_DIR = ROOT_DIR / "results" / "validation"


SEGMENTS = {
    "charge": {
        "T_pcm_0": 18.0,  # initial PCM temperature [°C]
        "total_time": 3.00 * 3600,  # [s]
        "volume_flow": 455 / 3600,  # device air flow [m^3/s]
    },
    "discharge": {
        "T_pcm_0": 44.2,
        "total_time": 2.25 * 3600,
        "volume_flow": 195 / 3600,
    },
}
T_COLD, T_HOT = 15.0, 47.0  # SoC reference temperatures [°C]

# Solver settings.
DT = 20.0  # initial/maximum time step [s]
DX = 33.3e-3  # axial cell length [m];
DY = 0.05e-3  # PCM node spacing [m]

# Reference series (Roman et al., 2024): every CSV holds (time [min],
# temperature [°C]). T_htf_in drives the model; T_htf_out and T_pcm are the
# numerical reference; the *_exp files are digitised measurement points (no
# header, any order) whose spread is shown as an envelope.
QUANTITIES = {"T_htf_out": "T_HTF_out", "T_pcm": "T_PCM"}  # name -> file prefix
measured = {}
experimental = {}
for name in SEGMENTS:
    measured[name] = {
        "T_htf_in": np.loadtxt(
            INPUT_DIR / f"T_HTF_in_{name}_Roman_2024.csv",
            delimiter=",",
            skiprows=1,
            unpack=True,
        ),
        "T_htf_out": np.loadtxt(
            OUTPUT_DIR / f"T_HTF_out_{name}_Roman_2024.csv",
            delimiter=",",
            skiprows=1,
            unpack=True,
        ),
        "T_pcm": np.loadtxt(
            OUTPUT_DIR / f"T_PCM_{name}_Roman_2024.csv",
            delimiter=",",
            skiprows=1,
            unpack=True,
        ),
    }
    experimental[name] = {
        quantity: np.loadtxt(
            OUTPUT_DIR / f"{prefix}_{name}_exp_Roman_2024.csv",
            delimiter=",",
            unpack=True,
        )
        for quantity, prefix in QUANTITIES.items()
    }

# =============================================================================
# 2. System & model definition
# =============================================================================

geometry = pm.FlatPlateGeometry(
    pm.FlatPlateGeometryParameters.from_YAML(CASE_DIR / "roman_2024_geometry.yaml")
)
pcm = pm.PCMParameters.from_YAML(CASE_DIR / "roman_2024_pcm_parameters.yaml")
htf = pm.HTFParameters.from_YAML(CASE_DIR / "roman_2024_htf_parameters.yaml")
wall = pm.WallParameters.from_YAML(CASE_DIR / "roman_2024_wall_parameters.yaml")
physics = pm.EnthalpyFormulation(pcm)
mesh = pm.UniformMeshPseudo2D(dx=DX, dy=DY)
model = pm.LHTESModel(geometry, physics, htf, wall, mesh, dt=DT)

print(f"plate length: {geometry.params.length:.2f} m ({mesh.Nx} axial cells)")
print(f"PCM conduction depth: {geometry.slab_length * 1e3:.1f} mm ({mesh.Ny} nodes)")
print(f"melting temperature: {pcm.Tm - C_TO_K:.1f} °C\n")

# =============================================================================
# 3. Running the model
# =============================================================================

results = {}
for name, segment in SEGMENTS.items():
    t_inlet_minutes, T_inlet_celsius = measured[name]["T_htf_in"]

    result = model.solve(
        T_pcm_0=segment["T_pcm_0"] + C_TO_K,
        total_time=segment["total_time"],
        operating_conditions=pm.SystemOperatingConditions(
            mass_flow=htf.rho * segment["volume_flow"],
            T_htf_in=(T_inlet_celsius + C_TO_K, t_inlet_minutes * 60.0),
            T_cold=T_COLD + C_TO_K,
            T_hot=T_HOT + C_TO_K,
        ),
        adaptive_time_step=True,
    )

    # The thermocouples sit at the adiabatic mid-plane, i.e. the symmetry
    # boundary; average over the axial cells for a store-wide value.
    results[name] = {
        "t": result.t,
        "T_htf_out": result.T_htf_out,
        "T_pcm": result.T_pcm[:, :, mesh.right()].mean(axis=1),
    }
    save_time_series(FIGS_DIR / f"{name}.csv", **results[name])

    T_htf_out, T_pcm = (
        results[name]["T_htf_out"] - C_TO_K,
        results[name]["T_pcm"] - C_TO_K,
    )
    print(
        f"{name}: {len(result.t) - 1} time steps, "
        f"HTF outlet {T_htf_out[0]:.1f} -> {T_htf_out[-1]:.1f} °C, "
        f"PCM {T_pcm[0]:.1f} -> {T_pcm[-1]:.1f} °C"
    )

# =============================================================================
# 4. Error metrics
# =============================================================================


def errors_at(t_ref_minutes, T_ref, t, T_model):
    """|model - reference| [°C] at the reference times within the simulation."""
    t_ref = t_ref_minutes * 60.0
    inside = t_ref <= t[-1]
    return np.abs(np.interp(t_ref[inside], t, T_model) - T_ref[inside])


rows = []
for name in SEGMENTS:
    t = results[name]["t"]
    for quantity in QUANTITIES:
        T_model = results[name][quantity] - C_TO_K
        numerical = errors_at(*measured[name][quantity], t, T_model)
        exp = errors_at(*experimental[name][quantity], t, T_model)
        rows.append(
            {
                "segment": name,
                "quantity": quantity,
                "MAE_numerical [C]": numerical.mean(),
                "MaxError_numerical [C]": numerical.max(),
                "MAE_experimental [C]": exp.mean(),
            }
        )
        print(
            f"{name} {quantity}: MAE {numerical.mean():.2f} °C "
            f"(max {numerical.max():.2f} °C) vs numerical, "
            f"{exp.mean():.2f} °C vs measurements"
        )
FIGS_DIR.mkdir(parents=True, exist_ok=True)
with open(FIGS_DIR / "metrics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(
        {k: f"{v:.4g}" if isinstance(v, float) else v for k, v in row.items()}
        for row in rows
    )

# =============================================================================
# 5. Plotting results
# =============================================================================

COLORS = {"T_htf_out": "#1f77b4", "T_pcm": "#ff7f0e"}  # per quantity
LABELS = {"T_htf_out": "HTF outlet", "T_pcm": "PCM at 5 mm"}
GREY = "#444444"
EXP_ALPHA = 0.25  # opacity of the measurement envelope
EXP_BIN = 2.0  # time bin of the measurement envelope [min]
# Smoothing of the envelope edges, against the noise of digitising the points
# from a graph: a rolling median over EXP_MEDIAN bins (removes spikes, keeps
# the steep transients), then a moving average over EXP_MEAN bins (removes
# the steps). 1: no smoothing.
EXP_MEDIAN = 5
EXP_MEAN = 3


def rolling(values, window, statistic):
    """Centred rolling `statistic` (np.median, np.mean); the window shrinks at
    both ends."""
    half = window // 2
    return np.array(
        [statistic(values[max(i - half, 0) : i + half + 1]) for i in range(len(values))]
    )


def smooth(values):
    return rolling(rolling(values, EXP_MEDIAN, np.median), EXP_MEAN, np.mean)


def min_max_envelope(t, values, bin_width):
    """(bin mean time, min, max) of scattered points, binned in time, with
    smoothed min and max."""
    bins = np.floor((t - t.min()) / bin_width).astype(int)
    occupied = np.unique(bins)
    return (
        np.array([t[bins == b].mean() for b in occupied]),
        smooth(np.array([values[bins == b].min() for b in occupied])),
        smooth(np.array([values[bins == b].max() for b in occupied])),
    )


# Slightly wider panels, so the three-column legend fits under them.
fig, axes = create_subplots(1, 2, panel_width=1.1, sharey=True)
for ax, name in zip(axes, SEGMENTS):
    envelopes = [min_max_envelope(*experimental[name][q], EXP_BIN) for q in QUANTITIES]
    band_plot(
        [t_minutes / 60.0 for t_minutes, _, _ in envelopes],
        [low for _, low, _ in envelopes],
        [high for _, _, high in envelopes],
        band_colors=list(COLORS.values()),
        alpha=EXP_ALPHA,
        ax=ax,
    )
    x, y, line_colors = [], [], []
    for quantity in QUANTITIES:  # model (solid) and numerical reference (dashed)
        t_ref, T_ref = measured[name][quantity]
        x += [results[name]["t"] / 3600.0, t_ref / 60.0]
        y += [results[name][quantity] - C_TO_K, T_ref]
        line_colors += [COLORS[quantity]] * 2
    xy_plot(
        x,
        y,
        line_colors=line_colors,
        linestyles=["-", "--"] * len(QUANTITIES),
        xlabel="Time [hours]",
        ylabel="Temperature [°C]" if ax is axes[0] else None,
        ax=ax,
    )
panel_titles(axes)

# Filled column by column: line style / shading = data source (top row),
# colour = quantity (bottom row).
figure_legend(
    fig,
    [
        legend_entry("Dynamic model", color=GREY),
        legend_entry(LABELS["T_htf_out"], kind="patch", color=COLORS["T_htf_out"]),
        legend_entry("Roman et al. (2024): numerical data", color=GREY, linestyle="--"),
        legend_entry(LABELS["T_pcm"], kind="patch", color=COLORS["T_pcm"]),
        legend_entry(
            "Roman et al. (2024): experimental data",
            kind="patch",
            color=GREY,
            alpha=EXP_ALPHA,
        ),
    ],
    ncols=3,
)
save_figure(fig, FIGS_DIR / "roman_2024.png")
print(f"\nresults saved to {FIGS_DIR}")
