# docs/

Documentation of the code.

- `src_architecture.png` / `src_architecture.svg`: architecture of `src/`:
  how a study script sets up a case, runs `LHTESModel` and uses the results;
  how the physics (`model/`) plugs into the generic solvers (`numerics/`);
  and how the surrogate (`Surrogate/`) is trained on the simulated cycles.

- `figures/`: figures of the README: the pillow-plate system, the coupling of
  the design and control stages, and the overview of the repository
  (`overview.svg`, `overview.png`).

## Models

- **Physics-based dynamic model** ([src/PhysicsModel](../src/PhysicsModel)): a
  pseudo-2D model of the storage system. The heat transfer fluid (HTF) is marched
  explicitly along the plate, and at every axial position the phase change
  material (PCM) layer is solved implicitly across its thickness with an
  enthalpy formulation. The two are two-way coupled through the wall
  temperature, with adaptive time stepping. The model is validated against
  the experiments of Roman et al. (2024).
- **Neural-network surrogate** ([src/Surrogate](../src/Surrogate)): a GRU
  network that estimates the state of charge (SoC) of the store from the
  history of the HTF inlet temperature and mass flow rate. It is trained on
  charge/discharge cycles simulated with the physics-based model.

The physics-based model is used for the design studies (operating conditions
and plate geometry) and to generate the surrogate's training data. The
surrogate is used for state estimation.
