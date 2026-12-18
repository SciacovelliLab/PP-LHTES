"""Constants shared by the packages of `src/` and the scripts."""

# Celsius to Kelvin offset [K]: T[K] = T[°C] + C_TO_K.
C_TO_K = 273.15

# Dataset splits of the surrogate training data, in order.
SPLITS = ("train", "val", "test_id", "test_ood")
