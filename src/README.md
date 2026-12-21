# src/

Model code, imported by the scripts in `main/` and `examples/`. An overview
diagram is in [docs/src_architecture.png](../docs/src_architecture.png).

Each package does only its own part, and the scripts connect them:

- `PhysicsModel/` and `Surrogate/` import no other `src/` package;
- `Postprocessing/` does every file read/write and plot, from plain arrays,
  and imports only `constants.py`;
- `constants.py`: shared constants (`C_TO_K`, dataset `SPLITS`).

## PhysicsModel/

Physics-based dynamic model of the store. Import it as
`import src.PhysicsModel as pm`.

- `model/`: **what** is solved (the physics).
  - `Domains/`: pillow-plate and flat-plate geometries (flow area,
    perimeters, PCM layer thickness, ...).
  - `Materials/`: PCM, HTF and wall properties, read from YAML.
  - `Submodels/`: the governing equations and closures:
    - PCM: enthalpy formulation of the melting/solidification problem,
      transient conduction across the PCM layer;
    - HTF: quasi-steady energy balance along the flow direction;
    - HTF-to-PCM heat transfer coefficient;
    - operating conditions: HTF inlet temperature and mass flow (constant,
      time series or function of time).
- `numerics/`: **how** it is solved (generic, no physics).
  - `Discretization/`: pseudo-2D mesh, finite-volume diffusion operator, and
    boundary-condition stencils (Neumann, zero-flux/symmetry, Robin).
  - `Solvers/`: Newton solver, fixed or adaptive time integration,
    explicit march, and the staggered coupled solver.
- `orchestrator.py`: `LHTESModel`, which sets the PCM boundary conditions
  (convective wall, symmetric mid-plane) and hands the physics to the coupled
  solver. Each time step marches the HTF along the plate, solves the PCM layer
  at every axial cell implicitly, and feeds the wall temperature back.
  `solve()` returns a `SimulationResult` (`simulation_result.py`): times,
  mesh positions, PCM enthalpy, temperature and melt fraction, HTF
  temperatures and the state of charge, as arrays. It writes no files.

## Surrogate/

GRU surrogate for SoC estimation. Everything except `input_data_generation`
needs PyTorch. The error metrics of its predictions are in `Postprocessing/`.

- `input_data_generation.py`: HTF inlet temperature and mass flow
  trajectories (and initial PCM state) of the training, validation and test
  cycles.
- `data_handling.py`: turns the simulated cycles (read with
  `Postprocessing.read_splits`) into input / target arrays, normalises them
  and wraps them as PyTorch datasets.
- `gru_model.py`: the GRU network; the initial SoC sets its initial hidden
  state.
- `loss_function.py`: MSE, plus an optional penalty that keeps the SoC monotonic
  (rising when charging, falling when discharging).
- `training.py`: model-agnostic training, checkpointing and prediction.

## Postprocessing/

Every file the code writes or reads back, the charging/discharging time,
and the general plotting functions. Nothing here depends on the physics model
or the surrogate:

- `save_results.py`: a `SimulationResult` (PCM field, HTF temperatures, SoC),
  time series and parameter sweeps as CSV, and reading them back.
- `cycle_io.py`: the surrogate training cycles: generated inputs, simulated
  cycles (`save_cycle_data`) and reading a dataset directory
  (`read_split`, `read_splits`).
- `performance_metrics.py`: time at which a series crosses a threshold.
- `error_metrics.py`: MAE, RMSE, max. error, R² (`cycle_metrics`, one
  cycle) and the direction violation rate of predicted against reference
  trajectories, summarised over cycles by `compute_metrics` (e.g. the
  surrogate against the dynamic model).

- one module per plot type: `xy_plot.py` (lines, optionally with error
  bars), `band_plot.py` (shaded areas between two curves), `scatter_plot.py`
  (markers), `bar_plot.py` (grouped bars), `box_plot.py` (distributions),
  `heatmap_plot.py`, `contour_plot.py`. Each draws into a given axis or a
  new figure, so they combine in one panel.
- `helpers.py`: panel grids (also a three-panel triangle), panel labels,
  figure legends (shared, or from explicit entries), shared colorbar, twin
  axis, shared y-range, zoom window, and `save_figure`.
- `style.py`: the shared figure style and colormap.

The plot types know nothing about the studies: the scripts in `main/` build
their figures from them with their own data.
