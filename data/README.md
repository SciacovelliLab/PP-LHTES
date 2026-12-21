# data/

Input data for the scripts in `main/` and `examples/`.

## Reference pillow-plate store

| File | Content |
|---|---|
| `pillow_plate_geometry.yaml` | Plate length and height, number of PCM layers, PCM layer thickness, plate thickness, HTF gap, weld-spot pattern and the PCM end-layer thickness of the volume correction (fixed at 40 mm) |
| `pcm_parameters.yaml` | PCM properties (RT-80HC, melting temperature 80 °C) |
| `htf_parameters.yaml` | HTF properties (water) |
| `wall_parameters.yaml` | Thermal conductivity of the plate wall |

## validation/

Validation case of Roman et al. (2024), a flat-plate air/PCM store, used by
`main/validation.py`:

- `roman_2024_*.yaml`: geometry and PCM, HTF and wall properties of the test
  stand.
- `input/`: HTF inlet temperature during charge and discharge, which drives
  the model.
- `output/`: reference HTF outlet and PCM temperatures that the model results
  are compared with.

Each CSV holds time [min] and temperature [°C].
