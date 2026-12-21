"""
Minimal example: a 10-minute charge of the reference pillow-plate store with
the physics-based model.

Steps: load the geometry and material data, build the mesh and the model,
solve, then save and plot the results. The HTF flows along the plate and the
PCM is solved across it at every axial cell, so melting varies along the
flow direction.

Run from the repository root: python -m examples.simple_pcm_simulation
"""

import pathlib

import src.PhysicsModel as pm
from src.Postprocessing import (
    contour_plot,
    heatmap_plot,
    save_figure,
    save_htf_result,
    save_pcm_result,
    save_soc_result,
    xy_plot,
)

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results" / "temporary"
FIGS_DIR = ROOT_DIR / "results" / "temporary" / "figs"


def main():
    geometry_params = pm.PillowPlateGeometryParameters.from_YAML(
        DATA_DIR / "pillow_plate_geometry.yaml"
    )
    geometry = pm.PillowPlateGeometry(geometry_params)

    pcm = pm.PCMParameters.from_YAML(DATA_DIR / "pcm_parameters.yaml")
    htf = pm.HTFParameters.from_YAML(DATA_DIR / "htf_parameters.yaml")
    wall = pm.WallParameters.from_YAML(DATA_DIR / "wall_parameters.yaml")
    physics = pm.EnthalpyFormulation(pcm)

    # Hot HTF stream, drives melting from the wall.
    T_pcm_0 = 300.0
    operating_conditions = pm.SystemOperatingConditions(
        mass_flow=0.5,
        T_htf_in=pcm.Tm + 10.0,
        T_cold=T_pcm_0,
        T_hot=pcm.Tm + 10.0,
    )

    mesh = pm.UniformMeshPseudo2D(dx=0.05, dy=geometry.slab_length / 20)
    solver = pm.LHTESModel(geometry, physics, htf, wall, mesh, dt=1.0)

    total_time = 600.0  # s
    result = solver.solve(
        T_pcm_0=T_pcm_0,
        total_time=total_time,
        operating_conditions=operating_conditions,
        adaptive_time_step=True,
    )

    save_pcm_result(result, RESULTS_DIR / "pcm_field.csv")
    save_htf_result(result, RESULTS_DIR / "htf_temperature.csv")
    save_soc_result(result, RESULTS_DIR / "state_of_charge.csv")

    n_axial = result.H_pcm.shape[1]

    print(f"results saved to {RESULTS_DIR}")

    # Wall temperature along the plate, against the HTF outlet and the melting
    # temperature. Saved by hand so the Tm line lands before the figure is written.
    axial_nodes = (0, n_axial // 2, n_axial - 1)
    T_wall = [result.T_pcm[:, i, mesh.left()] for i in axial_nodes]
    fig, ax = xy_plot(
        [result.t] * 4,
        T_wall + [result.T_htf_out],
        labels=["wall, inlet", "wall, middle", "wall, outlet", "HTF outlet"],
        xlabel="t [s]",
        ylabel="T [K]",
    )
    ax.axhline(pcm.Tm, color="k", linestyle="--", linewidth=1.5)
    save_figure(fig, FIGS_DIR / "temperatures.png")

    xy_plot(
        [result.t],
        [result.soc],
        xlabel="t [s]",
        ylabel="SoC [-]",
        path=FIGS_DIR / "state_of_charge.png",
    )

    # HTF temperature along the plate over time.
    heatmap_plot(
        result.x,
        result.t,
        result.T_htf,
        xlabel="x [m]",
        ylabel="t [s]",
        colorbar_label="T_htf [K]",
        path=FIGS_DIR / "htf_temperature.png",
    )

    # Melt front pushing into the PCM slab at the inlet.
    contour_plot(
        result.y * 1e3,
        result.t,
        result.melt_fraction[:, 0, :],
        xlabel="y [mm]",
        ylabel="t [s]",
        colorbar_label="melt fraction [-]",
        path=FIGS_DIR / "melt_fraction_inlet.png",
    )

    print(f"figures saved to {FIGS_DIR}")


if __name__ == "__main__":
    main()
