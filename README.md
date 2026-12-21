# PP-LHTES-Design-Control

Models for the design and state estimation of **pillow-plate latent heat
thermal energy storage (PP-LHTES)** systems.

This repository is part of the publication

> K Zhmud, A Vecchi, A Sciacovelli, **Integrated Dynamic and Neural Network Modelling for Design and State
> Estimation of Pillow Plate Latent Heat Storage Systems** , Journal of Energy Storage, 2026; https://doi.org/10.1016/j.est.2026.126304

<p align="center">
  <img src="docs/figures/pillow_plate_system.png" alt="Pillow-plate latent heat storage: a bundle of pillow plates in a tank with PCM, the HTF loop and the plate geometry" width="60%">
</p>

The storage is a bundle of pillow plates in a tank filled with phase change
material (PCM) (paraffin RT80-HC). The heat transfer fluid (HTF) (pressurized water) flows inside the plates.

<p align="center">
  <img src="docs/figures/design_control_coupling.png" alt="Coupling of the design stage (physics-based dynamic model) and the control stage (RNN-based surrogate)" width="90%">
</p>

The work couples a **design stage** and a **control stage**. In the design
stage, the physics-based model is used for parametric studies and a sensitivity
analysis of the controlled variables. These give the sensitive ranges, which
guide the training data, and the applicability ranges of the surrogate. In the
control stage, the surrogate predicts the SoC for real-time monitoring.

## Repository structure

```
.
├── data/         Input parameters (geometry, PCM, HTF, wall) and validation data
├── docs/         Figures and software architecture diagram
├── examples/     Minimal examples: one simulation, one surrogate SoC estimate
├── main/         Scripts that run the studies of the publication
├── references/   Bibliographic material
├── results/      Outputs written by the scripts (CSV files, figures, trained model)
├── src/          Model code: PhysicsModel, Surrogate, Postprocessing
└── tests/        Automated tests
```

The studies in `main/` call the models in `src/`, which read the input data in
`data/`:

![Overview: the studies in main/ call the physics-based model and the neural-network surrogate in src/, which use the input data in data/](docs/figures/overview.png)

Each folder has its own README with more detail. 
For how the modules in `src/`
interact with each other and with the scripts, see the architecture diagram
[docs/src_architecture.svg](docs/src_architecture.svg).

## Running the scripts

The scripts in `main/` (and `examples/`) import the model code as
`import src.PhysicsModel as pm`. They need a Python environment with the
dependencies from `requirements.txt` and with the repository root on its path.
The steps below set this up in a virtual environment `.venv` inside the
repository (Windows, PowerShell).

**Requirements:** Python 3.12 (or newer) and Git installed and available as
`python` and `git` in the terminal; check with `python --version` and
`git --version`.

### 1. One-time setup

Open PowerShell in the folder where the repository should go and run the
commands below, in order. You only do this once per computer. They:

a) create the virtual environment in the folder `.venv` (shown as
   `(pplhtes)` in the terminal once activated),
```powershell
python -m venv .venv --prompt pplhtes
```
b) Activate the environment
```powershell
.venv\Scripts\Activate.ps1
```
c) install the dependencies (numpy, scipy, matplotlib, pyyaml, torch) into it,
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the examples

The scripts in `main/` reproduce the studies of the publication and take a
long time to run, so start with the two short examples in `examples/`:

- `simple_pcm_simulation.py`: a 10-minute charge of the reference store with
  the physics-based model; shows how a simulation is set up.
- `simple_soc_estimation.py`: SoC estimation over random 10-hour cycles with the pretrained surrogate alone, without the physics-based model.
Activate the environment once per terminal and use plain `python`:

```powershell
.venv\Scripts\Activate.ps1
python -m examples.simple_pcm_simulation
python -m examples.simple_soc_estimation
```

The outputs are written to `results/temporary/`. More detail on both examples
is in [examples/README.md](examples/README.md).

**Scripts from the publication:** the scripts in `main/` are run the same way
(e.g. `python -m main.validation`). Which script reproduces
which study, and what each one produces, is listed in
[main/README.md](main/README.md).

## License

MIT, see [LICENSE](LICENSE).
