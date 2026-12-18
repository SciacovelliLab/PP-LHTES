"""
Minimal example: SoC estimation with the pretrained GRU estimator only,
without the physics-based model.

Steps:

1. Generate one random 10-hour cycle of each type, as in
   main/training_data_generation.py.
2. The estimator (results/trained_surrogate/SoC_estimator.pt) predicts the
   SoC of all cycles in one pass, from the inlet temperature, the mass flow
   and the initial SoC. The estimator file holds everything needed, so no
   training data is required.

Outputs (results/temporary/soc_estimation/):
- <cycle_id>_<cycle_type>.csv: t [s], T_htf_in [°C], m_dot [kg/s], SoC [-].
- <cycle_id>_<cycle_type>.png: inputs and estimated SoC, one figure per
  cycle.

Run from the repository root: python -m examples.simple_soc_estimation
"""

import pathlib
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.constants import C_TO_K
import src.PhysicsModel as pm
from src.Postprocessing import (
    create_subplots,
    save_figure,
    save_time_series,
    setup_style,
    xy_plot,
)
from src.Surrogate import InputGenerationConfig, generate_cycles
from src.Surrogate.data_handling import DERIVED_COLUMNS, NormStats
from src.Surrogate.gru_model import GRUSurrogate
from src.Surrogate.training import load_model

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODEL_PATH = ROOT_DIR / "results" / "trained_surrogate" / "SoC_estimator.pt"
RESULTS_DIR = ROOT_DIR / "results" / "temporary" / "soc_estimation"


# One random cycle of each type.
SEED = 0
N_CYCLES = {
    "example": {
        "id_step": 1,
        "id_non_uniform_step": 1,
        "id_sensitive": 1,
        "ood_ramp": 1,
        "ood_sine": 1,
    }
}


def estimator_inputs(cycle, features):
    """Input features `(T, n_features)` of one cycle, built as in training
    (derived features such as `dT_htf_in` from `DERIVED_COLUMNS`)."""
    columns = {"T_htf_in": cycle.T_htf_in, "m_dot": cycle.m_dot}
    columns.update({name: compute(columns) for name, compute in DERIVED_COLUMNS.items()})
    return np.column_stack([columns[name] for name in features])


def main():
    # Only the PCM enthalpy closures are used (melting temperature and SoC
    # definition); the physics-based model itself is not run.
    pcm = pm.PCMParameters.from_YAML(DATA_DIR / "pcm_parameters.yaml")
    physics = pm.EnthalpyFormulation(pcm)

    # Trained estimator and everything it was trained with.
    model, checkpoint = load_model(MODEL_PATH, GRUSurrogate)
    stats = NormStats.from_dict(checkpoint["stats"])
    features = checkpoint["features"]
    # SoC = 0 for solid PCM at T_cold, 1 for liquid PCM at T_hot [K].
    T_cold, T_hot = checkpoint["T_cold"], checkpoint["T_hot"]
    print(
        f"loaded {checkpoint['model_class']} {checkpoint['architecture']} "
        f"(epoch {checkpoint['epoch']}), features {features}"
    )

    # Random inputs. The other generator settings keep their defaults, the
    # same as in main/training_data_generation.py: 10 h sampled every 10 s,
    # T_htf_in in 10-150 °C, m_dot in 0.1-2 kg/s, T_pcm_0 in 20-130 °C.
    config = InputGenerationConfig(T_m=pcm.Tm - C_TO_K, n_cycles=N_CYCLES, seed=SEED)
    cycles = generate_cycles(config)
    SoC_0 = [
        physics.temperature_to_SoC(
            cycle.T_pcm_0 + C_TO_K, T_cold, T_hot, melt_fraction=cycle.melt_fraction_0
        )
        for cycle in cycles
    ]

    # All cycles share one time grid, so they go through the model as one
    # batch: x (n_cycles, T, n_features), x0 (n_cycles, n_initial).
    x = np.stack([stats.normalise_inputs(estimator_inputs(cycle, features)) for cycle in cycles])
    x0 = np.stack([stats.normalise_initial([soc]) for soc in SoC_0])
    start = time.perf_counter()
    with torch.no_grad():
        prediction = model(
            torch.tensor(x, dtype=torch.float32), torch.tensor(x0, dtype=torch.float32)
        )
    elapsed = time.perf_counter() - start
    SoC = stats.denormalise_target(prediction.numpy())[..., 0]  # (n_cycles, T)

    print(
        f"\nestimated {len(cycles)} cycles of {config.duration_h:.0f} h "
        f"({config.n_steps} steps each) in {elapsed:.2f} s"
    )
    for cycle, soc_0, soc in zip(cycles, SoC_0, SoC):
        print(
            f"  {cycle.cycle_id} ({cycle.cycle_type:19s}): T_pcm_0 {cycle.T_pcm_0:5.1f} °C, "
            f"SoC {100 * soc_0:5.1f} % -> {100 * soc[-1]:5.1f} %"
        )
        save_time_series(
            RESULTS_DIR / f"{cycle.cycle_id}_{cycle.cycle_type}.csv",
            t=cycle.t,
            T_htf_in=cycle.T_htf_in,
            m_dot=cycle.m_dot,
            SoC=soc,
        )

    # One figure per cycle: inputs (top two panels) and estimated SoC (bottom).
    setup_style()
    for cycle, soc in zip(cycles, SoC):
        fig, axes = create_subplots(
            3,
            1,
            panel_height=0.6,
            sharex=True,
        )
        t_hours = cycle.t / 3600.0
        _, ax = xy_plot(
            [t_hours],
            [cycle.T_htf_in],
            ylabel=r"$T_{htf,in}$ [°C]",
            title=f"{cycle.cycle_id} ({cycle.cycle_type})",
            ax=axes[0],
        )
        ax.axhline(pcm.Tm - C_TO_K, color="k", linestyle="--", linewidth=1.0)
        xy_plot(
            [t_hours],
            [cycle.m_dot],
            ylabel=r"$\dot{m}_{htf}$ [kg/s]",
            ax=axes[1],
        )
        xy_plot(
            [t_hours],
            [100.0 * soc],
            xlabel="Time [hours]",
            ylabel="Estimated SoC [%]",
            ax=axes[2],
        )
        save_figure(fig, RESULTS_DIR / f"{cycle.cycle_id}_{cycle.cycle_type}.png")
        plt.close(fig)

    print(f"\nresults saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
