# main/

Entry-point scripts that run the studies of the publication. Each script reads
its inputs from `data/`, builds and runs the models from `src/`, and writes CSV
files and figures to its own folder under `results/`. The scripts contain no
model logic; they set up the cases, run them, compute the results and build
their figures from the general plot types of `src/Postprocessing` (line,
band, scatter, heatmap and contour plots, panel grids and legends).
The figures of the publication and the files they are saved to are listed in
the [results README](../results/README.md).

The surrogate data generation, the surrogate sweep and the geometry
generalization study skip the cases that are already saved.

Run every script from the repository root (environment setup: see the
[top-level README](../README.md)):

```powershell
python -m main.validation
```

All settings (sweep ranges, operating conditions, solver tolerances, number of
parallel worker processes, ...) are constants in section 1, *Input data*, at
the top of each script. The docstring at the top of each script describes the
procedure and every output file in detail.

## Physics-based model

The validation case uses the flat-plate test stand in `data/validation/`; all
other scripts use the reference pillow-plate store defined by the YAML files
in `data/`.

| Script | What it does | Output folder in `results/` |
|---|---|---|
| `validation.py` | Validates the model against the charge and discharge experiments of Roman et al. (2024) on a flat-plate air/PCM store. The measured HTF inlet temperature drives the model; the predicted HTF outlet temperature and PCM temperature are compared with the numerical reference and the measurements. | `validation/` |
| `mesh_independence_study.py` | Mesh and time-step independence: varies the axial cell length, the PCM node spacing and the tolerance of the adaptive time step, one at a time, over a full charge and discharge. | `mesh_independence_study/` |
| `control_variables_study.py` | Charging and discharging time (time to reach SoC = 0.9 / 0.1) as a function of the HTF inlet temperature and mass flow rate. | `control_variables_study/` |
| `geometry_parameters_study.py` | Charging and discharging time as a function of plate length, plate height and PCM layer thickness, at a fixed storage capacity (the number of PCM layers is adjusted to meet it). | `geometry_parameters_study/` |

## Neural-network surrogate

| Script | What it does | Output folder in `results/` |
|---|---|---|
| `training_data_generation.py` | Generates random HTF inlet temperature and mass flow trajectories, simulates each cycle with the physics-based model, and saves inputs and outputs on a common time grid, split into `train`, `val`, `test_id` (in-distribution) and `test_ood` (out-of-distribution: ramps and sines). `SAMPLING` selects the training-set strategy: `"uniform"` (balanced, full operating envelope) or `"sensitive"` (20 of the 40 training cycles confined to the high-sensitivity region, 40-120 °C and 0.2-0.6 kg/s). An interrupted run can be restarted; finished cycles are skipped. | `surrogate_data/no_sensitive_ranges/` (uniform), `surrogate_data/with_sensitive_ranges/` (sensitive) |
| `surrogate_training.py` | Trains a GRU SoC estimator (Adam, early stopping, optional SoC monotonicity penalty) on the uniform-sampling cycles and evaluates it on all splits (MAE, RMSE, max. error, R², direction violation rate). Its settings are those of the estimator of the publication; a re-run replaces `SoC_estimator.pt`. | `trained_surrogate/` |
| `surrogate_sweep.py` | Trains the GRU for every sampling variant (uniform / sensitive region), monotonicity weight lambda_mono (0-100), architecture (5) and seed (15), 1200 runs, and evaluates each on the test cycles: median and IQR of MAE and direction violation rate, the share of wrong-direction motion in the first 100 steps, and the trajectories of the best model per lambda_mono. | `surrogate_sweep/` |
| `soc_estimator_testing.py` | Tests the pretrained SoC estimator of the publication (`results/trained_surrogate/SoC_estimator.pt`: GRU with 2 layers of 256 units, trained with the monotonicity penalty) on the `test_id` and `test_ood` cycles. Writes the error metrics, one figure per test cycle comparing the estimated SoC with the dynamic model, and the two-cycle figure of the publication. | `trained_surrogate/SoC_estimator_testing/` |
| `geometry_generalization_study.py` | Runs the test cycles through the dynamic model of other plate lengths and PCM layer thicknesses (PCM volume matched to the reference store) and compares the SoC with the estimate of the pretrained estimator, which was trained on the reference store only. | `geometry_generalization/` |
