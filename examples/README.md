# examples/

Minimal, runnable examples of the model code.

- `simple_pcm_simulation.py`: the shortest complete use of the physics-based
  model. It loads the reference pillow-plate store from `data/`, runs a
  10-minute charge, and writes the PCM field, HTF temperatures and SoC
  (CSV and figures) to `results/temporary/`. Start here to see how a
  simulation is set up.
- `simple_soc_estimation.py`: the shortest use of the neural-network
  surrogate, without the physics-based model. It generates random 10-hour
  HTF inlet trajectories (inlet temperature and mass flow) and random initial
  PCM states, as in `main/training_data_generation.py`: one cycle of each
  type (step, non-uniform step, sensitive region, ramp, sine). The pretrained
  GRU estimator `results/trained_surrogate/SoC_estimator.pt` then predicts
  the SoC of all cycles in one batch, in under a second. The inputs and
  estimated SoC (a CSV and a figure per cycle) are written to
  `results/temporary/soc_estimation/`.

Run from the repository root, once the virtual environment is created and activated (see the instructions in the [top-level README](../README.md)):

```powershell
python -m examples.simple_pcm_simulation
python -m examples.simple_soc_estimation
```
