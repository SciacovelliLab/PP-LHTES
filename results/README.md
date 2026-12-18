# results/

Outputs written by the scripts in `main/` and `examples/`: CSV files, figures
and the trained surrogate. Each script writes to its own folder, which is
created on the first run:

| Folder | Written by |
|---|---|
| `validation/` | `main/validation.py` |
| `mesh_independence_study/` | `main/mesh_independence_study.py` |
| `control_variables_study/` | `main/control_variables_study.py` |
| `geometry_parameters_study/` | `main/geometry_parameters_study.py` |
| `surrogate_data/no_sensitive_ranges/` | `main/training_data_generation.py` with `SAMPLING = "uniform"` |
| `surrogate_data/with_sensitive_ranges/` | `main/training_data_generation.py` with `SAMPLING = "sensitive"` |
| `trained_surrogate/` | `main/surrogate_training.py`: the pretrained estimator `SoC_estimator.pt`, `training_history.csv`, `metrics.csv`, `learning_curve.png` |
| `trained_surrogate/SoC_estimator_testing/` | `main/soc_estimator_testing.py` |
| `surrogate_sweep/` | `main/surrogate_sweep.py`: `runs.csv`, `cycle_metrics.csv`, `best_predictions/`, `sweep_summary.csv`, `early_share.csv` and the figures |
| `geometry_generalization/` | `main/geometry_generalization_study.py` |
| `temporary/` | `examples/simple_pcm_simulation.py` |
| `temporary/soc_estimation/` | `examples/simple_soc_estimation.py` |

The docstring at the top of each script lists the files it writes.

## Figures of the publication

Every figure is built by the script that computes its data, from the plot
types of `src/Postprocessing`. Figs. 1-3 and 5 and the right part of Fig. 6
are schematics, not results.

| Figure | File | Script |
|---|---|---|
| 4 | `validation/roman_2024.png` | `validation.py` |
| 6 (left) | `surrogate_data/no_sensitive_ranges/input_families.png` | `training_data_generation.py` |
| 7 | `control_variables_study/time_series/time_series_m0.30.png` | `control_variables_study.py` |
| 8 | `geometry_parameters_study/soc_vs_spacing.png` | `geometry_parameters_study.py` |
| 9 | `geometry_parameters_study/charge_discharge_time.png` | `geometry_parameters_study.py` |
| 10 | `control_variables_study/charge_discharge_time.png` | `control_variables_study.py` |
| 11 | `surrogate_sweep/lambda_sweep.png` | `surrogate_sweep.py` |
| 12 | `trained_surrogate/SoC_estimator_testing/examples_test_id.png` | `soc_estimator_testing.py` |
| 13 | `surrogate_sweep/early_share.png` | `surrogate_sweep.py` |
| 14 | `surrogate_sweep/early_trajectories.png` | `surrogate_sweep.py` |
| 15 | `geometry_generalization/mae_heatmap.png` | `geometry_generalization_study.py` |
| 16 | `geometry_generalization/soc_trajectories.png` | `geometry_generalization_study.py` |
| 17 | `mesh_independence_study/convergence.png` | `mesh_independence_study.py` |
| 18 | `mesh_independence_study/soc_charge.png` | `mesh_independence_study.py` |
